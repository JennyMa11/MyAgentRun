"""Benchmark result records, summaries and report formats."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import cast

from myagentrun.evaluation.outcomes import VerificationSummary, verdict_label


@dataclass(frozen=True, slots=True)
class TaskMetrics:
    """Measured outcome and harness statistics for one task run.

    The fields are grouped by the question they answer: ``success``/``status``/
    ``failure_*`` answer *what happened*, the token and latency fields answer *what it
    cost*, and ``retries``/``permission_denied``/``unsafe_blocked`` answer *did the
    harness behave as specified*.
    """

    task_id: str
    success: bool
    status: str
    steps: int
    tokens: int
    cost_usd: float
    tool_calls: int
    latency_ms: float
    failure_type: str | None
    verifier_exit_code: int | None
    trace_path: str
    category: str = "general"
    repo_commit: str | None = None
    seed: int = 0
    model: str = "scripted"
    retries: int = 0
    retry_successes: int = 0
    permission_denied: int = 0
    unsafe_blocked: int = 0
    run_index: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    failure_category: str = "none"
    failure_layer: str = "success"
    failure_reason: str = ""
    model_ms: float = 0.0
    tool_ms: float = 0.0
    harness_ms: float = 0.0
    ttft_ms: float | None = None
    prefill_tokens_per_second: float | None = None
    decode_tokens_per_second: float | None = None
    peak_memory_gb: float | None = None
    loop_guard_triggers: int = 0
    model_format_retries: int = 0
    process_peak_gb: float | None = None
    process_memory_source: str | None = None
    system_free_before_percent: float | None = None
    system_free_after_percent: float | None = None
    # Optional for compatibility with pre-verifier study checkpoints.
    run_id: str | None = None
    verified_success: bool | None = None
    verification_mode: str = "unknown"
    verification_error: str | None = None
    verifier_ms: float | None = None
    verifier_isolation: dict[str, object] | None = None
    evidence_path: str | None = None
    unknown_usage_calls: int | None = None


def _flatten_conditions(prefix: str, payload: Mapping[str, object]) -> list[str]:
    """Render nested conditions as flat ``a.b: value`` bullets.

    Nested one level because the two facts a reader needs first — which model,
    which rate card — live at different depths, and a single nested JSON blob
    makes them equally hard to find.
    """
    rows: list[str] = []
    for key in sorted(payload):
        name = f"{prefix}.{key}" if prefix else key
        value = payload[key]
        if isinstance(value, dict):
            rows.extend(_flatten_conditions(name, cast("dict[str, object]", value)))
        else:
            rows.append(f"- `{name}`: {json.dumps(value, sort_keys=True)}")
    return rows


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Task outcomes, computed aggregate metrics, and the conditions they held under."""

    name: str
    schema_version: str
    results: tuple[TaskMetrics, ...]
    # Which model and which rate card produced these numbers.  A cost figure
    # without its tariff is not a measurement, so the conditions travel inside
    # the report instead of living in a shell history.
    model: dict[str, object] | None = None

    def aggregate(self) -> dict[str, float | int]:
        """Compute comparable success, cost, and latency metrics over all runs."""
        count = len(self.results)
        if count == 0:
            return {
                "tasks": 0,
                "runs": 0,
                "success_rate": 0.0,
                "pass_at_k": 0.0,
                "average_steps": 0.0,
                "average_tokens": 0.0,
                "average_tool_calls": 0.0,
                "average_latency_ms": 0.0,
                "average_model_ms": 0.0,
                "average_tool_ms": 0.0,
                "average_harness_ms": 0.0,
                "total_cost_usd": 0.0,
                "average_cost_usd": 0.0,
                "cost_per_success_usd": 0.0,
                "cached_input_tokens": 0,
                "cached_input_share": 0.0,
                "retry_success_rate": 0.0,
                "permission_denied": 0,
                "unsafe_blocked": 0,
            }
        retries = sum(result.retries for result in self.results)
        retry_successes = sum(result.retry_successes for result in self.results)
        successes = sum(result.success for result in self.results)
        total_cost = sum(result.cost_usd for result in self.results)
        total_input = sum(result.input_tokens for result in self.results)
        cached = sum(result.cached_input_tokens for result in self.results)
        task_ids = {result.task_id for result in self.results}
        tasks_with_success = {result.task_id for result in self.results if result.success}
        return {
            "tasks": len(task_ids),
            "runs": count,
            "success_rate": successes / count,
            "pass_at_k": len(tasks_with_success) / len(task_ids) if task_ids else 0.0,
            "average_steps": sum(result.steps for result in self.results) / count,
            "average_tokens": sum(result.tokens for result in self.results) / count,
            "average_tool_calls": sum(result.tool_calls for result in self.results) / count,
            "average_latency_ms": sum(result.latency_ms for result in self.results) / count,
            "average_model_ms": sum(result.model_ms for result in self.results) / count,
            "average_tool_ms": sum(result.tool_ms for result in self.results) / count,
            "average_harness_ms": sum(result.harness_ms for result in self.results) / count,
            "total_cost_usd": total_cost,
            "average_cost_usd": total_cost / count,
            "cost_per_success_usd": total_cost / successes if successes else 0.0,
            "cached_input_tokens": cached,
            "cached_input_share": cached / total_input if total_input else 0.0,
            "retry_success_rate": (retry_successes / retries) if retries else 0.0,
            "permission_denied": sum(result.permission_denied for result in self.results),
            "unsafe_blocked": sum(result.unsafe_blocked for result in self.results),
        }

    def verification_summary(self) -> VerificationSummary:
        """Report independently verified artifacts alongside end-to-end success."""
        return VerificationSummary.from_outcomes(
            (result.status, result.verified_success) for result in self.results
        )

    def failure_type_counts(self) -> dict[str, int]:
        """Count tasks by terminal failure type."""
        counts: dict[str, int] = {}
        for result in self.results:
            key = result.failure_type or "none"
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    def failure_category_counts(self) -> dict[str, int]:
        """Count runs by taxonomy category."""
        counts: dict[str, int] = {}
        for result in self.results:
            counts[result.failure_category] = counts.get(result.failure_category, 0) + 1
        return dict(sorted(counts.items()))

    def failure_layer_counts(self) -> dict[str, int]:
        """Count runs by responsible layer: success, harness, agent, or environment."""
        counts: dict[str, int] = {"success": 0, "harness": 0, "agent": 0, "environment": 0}
        for result in self.results:
            counts[result.failure_layer] = counts.get(result.failure_layer, 0) + 1
        return counts

    def repeat_variance(self) -> dict[str, float]:
        """Report run-to-run spread for tasks that were repeated.

        A single-sample real-model result cannot be distinguished from a lucky one,
        so the spread is a first-class output rather than a footnote.
        """
        grouped: dict[str, list[TaskMetrics]] = {}
        for result in self.results:
            grouped.setdefault(result.task_id, []).append(result)
        repeated = [items for items in grouped.values() if len(items) > 1]
        if not repeated:
            return {"repeated_tasks": 0.0, "success_spread": 0.0, "token_spread": 0.0}
        success_spreads = [
            max(item.success for item in items) - min(item.success for item in items)
            for items in repeated
        ]
        token_spreads = []
        for items in repeated:
            highest = max(item.tokens for item in items)
            lowest = min(item.tokens for item in items)
            token_spreads.append((highest - lowest) / max(1, highest))
        return {
            "repeated_tasks": float(len(repeated)),
            "success_spread": sum(success_spreads) / len(success_spreads),
            "token_spread": sum(token_spreads) / len(token_spreads),
        }

    def category_counts(self) -> dict[str, int]:
        """Count tasks by declared category."""
        counts: dict[str, int] = {}
        for result in self.results:
            counts[result.category] = counts.get(result.category, 0) + 1
        return dict(sorted(counts.items()))

    def to_json(self) -> str:
        """Serialize a stable machine-readable report."""
        payload: dict[str, object] = {
            "name": self.name,
            "schema_version": self.schema_version,
            "aggregate": self.aggregate(),
            "verification": self.verification_summary().to_json(),
            "repeat_variance": self.repeat_variance(),
            "failure_types": self.failure_type_counts(),
            "failure_categories": self.failure_category_counts(),
            "failure_layers": self.failure_layer_counts(),
            "categories": self.category_counts(),
            "results": [asdict(result) for result in self.results],
        }
        if self.model is not None:
            # Omitted rather than written as null when unknown: an absent
            # condition means "not recorded", which is not the same claim as
            # "there was no model".
            payload["model"] = self.model
        return json.dumps(payload, indent=2, sort_keys=True)

    def to_jsonl(self) -> str:
        """Serialize one task metrics record per line for append-only analysis."""
        return "".join(json.dumps(asdict(result), sort_keys=True) + "\n" for result in self.results)

    def _verification_details(self) -> list[str]:
        if not any(
            row.verification_mode in {"overlay", "artifacts"} or row.unknown_usage_calls
            for row in self.results
        ):
            return []
        lines = [
            "| Task | Run | Mode | Verifier (ms) | Verification error | Unknown usage calls |",
            "| --- | ---: | --- | ---: | --- | ---: |",
        ]
        for row in self.results:
            duration = f"{row.verifier_ms:.1f}" if row.verifier_ms is not None else "—"
            unknown = row.unknown_usage_calls if row.unknown_usage_calls is not None else "—"
            lines.append(
                f"| {row.task_id} | {row.run_index} | {row.verification_mode} | {duration} | "
                f"{row.verification_error or '—'} | {unknown} |"
            )
        return [*lines, ""]

    def to_markdown(self) -> str:
        """Render a human-readable Markdown summary with a per-task table."""
        aggregate = self.aggregate()
        layers = self.failure_layer_counts()
        variance = self.repeat_variance()
        lines = [
            f"# Benchmark report: {self.name}",
            "",
            f"- Schema version: `{self.schema_version}`",
            f"- Tasks: {aggregate['tasks']} ({aggregate['runs']} runs)",
            f"- Success rate: {aggregate['success_rate']:.0%} (finished and criterion passed)",
            f"- Pass@k (task solved at least once): {aggregate['pass_at_k']:.0%}",
            f"- Average steps: {aggregate['average_steps']:.2f}",
            f"- Average tokens: {aggregate['average_tokens']:.1f}",
            f"- Cached input tokens: {aggregate['cached_input_tokens']} "
            f"({aggregate['cached_input_share']:.0%} of input)",
            f"- Average tool calls: {aggregate['average_tool_calls']:.2f}",
            f"- Average latency: {aggregate['average_latency_ms']:.1f} ms "
            f"(model {aggregate['average_model_ms']:.1f} / "
            f"tool {aggregate['average_tool_ms']:.1f} / "
            f"harness {aggregate['average_harness_ms']:.1f})",
            f"- Total cost: ${aggregate['total_cost_usd']:.6f}",
            f"- Cost per successful run: ${aggregate['cost_per_success_usd']:.6f}",
            f"- Retry success rate: {aggregate['retry_success_rate']:.0%}",
            f"- Permission denied: {aggregate['permission_denied']}",
            f"- Unsafe actions blocked: {aggregate['unsafe_blocked']}",
            "",
        ]
        if self.model is not None:
            lines += ["## Model and rate card", ""]
            lines += _flatten_conditions("", self.model)
            lines += [""]
        lines += self.verification_summary().markdown()
        lines += self._verification_details()
        lines += [
            "## Outcome by layer",
            "",
            "| Layer | Runs | Meaning |",
            "| --- | --- | --- |",
            f"| success | {layers['success']} | finished and the criterion passed |",
            f"| harness | {layers['harness']} | the runtime correctly bounded the agent |",
            f"| agent | {layers['agent']} | the model had a working harness and still failed |",
            f"| environment | {layers['environment']} | the provider or verifier failed |",
            "",
        ]
        if layers.get("cancelled"):
            lines.insert(-1, f"| cancelled | {layers['cancelled']} | cancelled by caller |")
        if variance["repeated_tasks"]:
            lines += [
                f"- Repeated tasks: {variance['repeated_tasks']:.0f}; "
                f"mean success spread {variance['success_spread']:.2f}; "
                f"mean token spread {variance['token_spread']:.0%}",
                "",
            ]
        lines += [
            "| Task | Run | Category | Loop | Verified | Success | Steps | Tokens | Tool calls |"
            " Latency (ms) | Cost (USD) | Category of failure |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        lines.extend(
            f"| {result.task_id} | {result.run_index} | {result.category} | "
            f"{result.status} | {verdict_label(value=result.verified_success)} | "
            f"{'yes' if result.success else 'no'} | {result.steps} | {result.tokens} | "
            f"{result.tool_calls} | {result.latency_ms:.1f} | {result.cost_usd:.6f} | "
            f"{result.failure_category} |"
            for result in self.results
        )
        lines += ["", "## Failure categories", ""]
        lines += [f"- `{name}`: {count}" for name, count in self.failure_category_counts().items()]
        lines += ["", "## Raw failure types", ""]
        lines += [f"- `{name}`: {count}" for name, count in self.failure_type_counts().items()]
        return "\n".join(lines) + "\n"
