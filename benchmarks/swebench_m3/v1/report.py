"""Use a fixed denominator and explicit missing pairs for both Lite20 comparisons."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from benchmarks.swebench_context.v1 import run as sweep
from benchmarks.swebench_m3.v1.protocol import ARMS

from myagentrun.benchmark.public_swe import write_json


def compare(rows: list[dict[str, Any]], candidate: str) -> dict[str, Any]:
    """Compare the same task ID, with no estimates for incomplete evidence."""
    index = {(row["instance_id"], row["arm"]): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("duplicate task and arm")
    pairs = []
    counts: Counter[str] = Counter()
    for left in rows:
        if left["arm"] != "control":
            continue
        right = index[left["instance_id"], candidate]
        evidence = (left["success"], right["success"])
        outcome = {
            (True, True): "both_pass",
            (True, False): "control_only",
            (False, True): "candidate_only",
            (False, False): "neither",
        }.get(evidence, "unscored")
        counts[outcome] += 1
        tokens_complete = all(
            row.get("usage_audited") and not row["unknown_usage_calls"] for row in (left, right)
        )
        left_duration, right_duration = left.get("duration_ms"), right.get("duration_ms")
        pairs.append(
            {
                "instance_id": left["instance_id"],
                "run_ids": [left.get("run_id"), right.get("run_id")],
                "outcome": outcome,
                "tokens_delta": right["tokens"] - left["tokens"] if tokens_complete else None,
                "duration_delta_ms": right_duration - left_duration
                if left_duration is not None and right_duration is not None
                else None,
            }
        )
    deltas = [p["tokens_delta"] for p in pairs if p["tokens_delta"] is not None]
    durations = [p["duration_delta_ms"] for p in pairs if p["duration_delta_ms"] is not None]
    return {
        "declared_pairs": len(pairs),
        "outcomes": dict(counts),
        "pairs_with_complete_usage": len(deltas),
        "pairs_with_duration": len(durations),
        "mean_paired_token_delta": mean(deltas) if deltas else None,
        "mean_paired_duration_delta_ms": mean(durations) if durations else None,
        "pairs": pairs,
    }


def publish(root: Path, protocol: dict[str, Any], rows: list[dict[str, Any]], state: str) -> None:
    arms = {}
    for arm in ARMS:
        subset = [row for row in rows if row["arm"] == arm]
        summary = sweep.summarize_arm(subset, protocol["nominal_tokens_per_arm"])
        if any(not row.get("usage_audited") for row in subset):
            summary["actual_total_tokens"] = None
            if summary["total_budget_satisfied"] is True:
                summary["total_budget_satisfied"] = None
        summary["failure_reasons"] = dict(
            Counter(
                row.get("failure_category") or row.get("evaluation_status") or row["status"]
                for row in subset
                if row["success"] is not True
            )
        )
        summary["pruned_result_steps"] = sum(row.get("pruned_result_steps", 0) for row in subset)
        summary["completion_checks"] = sum(row.get("completion_checks", 0) for row in subset)
        arms[arm] = summary
    write_json(
        root / "report.json",
        {
            "schema_version": "m3-lite20-v1",
            "status": state,
            "protocol_sha256": sweep.sha(root / "protocol.json"),
            "source_tree_sha256": protocol["reproduction_hash"],
            "arms": arms,
            "comparisons": {arm: compare(rows, arm) for arm in ARMS if arm != "control"},
            "results": rows,
        },
    )
