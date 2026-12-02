# ruff: noqa: RUF001 -- Chinese report typography
"""Audit a frozen Lite20 checkpoint and render it as Markdown."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from benchmarks.swebench_context.v1 import run as sweep
from benchmarks.swebench_m3.v1.protocol import ARMS, read_selection, schedule, verify_preflight
from benchmarks.swebench_m3.v1.report import compare

from myagentrun.benchmark.swebench_smoke import SmokeSelection
from myagentrun.evaluation import TraceRun


def audit(
    root: Path, report: dict[str, Any], selection: SmokeSelection, protocol: dict[str, Any]
) -> None:
    """Recheck the matrix and independently graded rows before presenting results."""
    expected = Counter((row["instance_id"], row["arm"]) for row in schedule(selection))
    observed = Counter((row["instance_id"], row["arm"]) for row in report["results"])
    if observed != expected:
        raise ValueError("checkpoint does not contain exactly the fixed Lite20 matrix")
    protocol_hash = sweep.sha(root / "protocol.json")
    if report["protocol_sha256"] != protocol_hash:
        raise ValueError("report protocol differs from the frozen protocol")
    _audit_totals(report, selection)
    tasks = {task.instance_id: task for task in selection.tasks}
    images = json.loads((root / "images.json").read_text())
    resources = protocol["resources"]
    run_ids: set[str] = set()
    containers: set[str] = set()
    for row in report["results"]:
        task = tasks[row["instance_id"]]
        directory = root / "runs" / row["arm"] / task.instance_id
        if (run_id := row.get("run_id")) is not None:
            if run_id in run_ids:
                raise ValueError(f"duplicate run identity: {run_id}")
            run_ids.add(run_id)
        if row.get("usage_audited"):
            _audit_usage(directory, row)
        if row.get("usage_audited") or type(row["success"]) is bool:
            _audit_isolation(directory, images[task.instance_id], resources, containers)
        if type(row["success"]) is bool:
            sidecar = json.loads((directory / "sidecar.json").read_text())
            verifier = directory / "verifier/report.json"
            _audit_isolation(verifier.parent, images[task.instance_id], resources, containers)
            if any(
                (
                    sidecar["case_id"] != task.instance_id,
                    sidecar["arm"] != row["arm"],
                    sidecar["run_id"] != row["run_id"],
                    sidecar["criterion_source"] != selection.official_commit,
                    sidecar["task_digest"] != task.task_digest,
                    sidecar["protocol_sha256"] != protocol_hash,
                    sidecar["patch_sha256"] != sweep.sha(directory / "model.patch"),
                    row["trace_sha256"] != sweep.sha(directory / "trace.jsonl"),
                    row["verifier_sha256"] != sweep.sha(verifier),
                )
            ):
                raise ValueError(f"mismatched case evidence: {task.instance_id}/{row['arm']}")
            independent = json.loads(verifier.read_text())
            if independent.get("failure_type") == "patch_apply_failed":
                verdict = False
            else:
                _audit_scorer_logs(verifier.parent)
                verdict = independent[task.instance_id]["resolved"]
            if verdict is not row["success"] or verdict is not sidecar["resolved"]:
                raise ValueError(f"independent verdict mismatch: {task.instance_id}/{row['arm']}")


def _audit_isolation(
    directory: Path, image: str, resources: dict[str, Any], containers: set[str]
) -> None:
    recorded = json.loads((directory / "isolation.json").read_text())
    expected = {
        "image": image,
        "mounts": [],
        "network": "none",
        "privileged": False,
        "cap_drop": ["ALL"],
        "memory_bytes": resources["memory_mb"] * 1024 * 1024,
        "nano_cpus": resources["cpus"] * 1_000_000_000,
        "pids_limit": resources["pids"],
    }
    name = recorded["container"]
    if (
        any(recorded[key] != value for key, value in expected.items())
        or "no-new-privileges" not in recorded["security_opt"]
        or name in containers
    ):
        raise ValueError(f"container isolation evidence mismatch: {directory}")
    containers.add(name)


def _audit_scorer_logs(directory: Path) -> None:
    metadata = json.loads((directory / "log-metadata.json").read_text())
    raw = directory / "test_output.raw"
    normalized = directory / "test_output.txt"
    if (
        metadata["raw_size_bytes"] != raw.stat().st_size
        or metadata["raw_sha256"] != sweep.sha(raw)
        or metadata["normalized_sha256"] != sweep.sha(normalized)
    ):
        raise ValueError(f"independent scorer logs changed: {directory}")


def _audit_totals(report: dict[str, Any], selection: SmokeSelection) -> None:
    for arm in ARMS:
        rows = [row for row in report["results"] if row["arm"] == arm]
        expected = sweep.summarize_arm(rows, selection.total_tokens)
        if any(not row.get("usage_audited") for row in rows):
            expected["actual_total_tokens"] = None
            if expected["total_budget_satisfied"] is True:
                expected["total_budget_satisfied"] = None
        published = report["arms"][arm]
        if any(published[key] != value for key, value in expected.items()):
            raise ValueError(f"inconsistent arm totals: {arm}")
    pairs = {arm: compare(report["results"], arm) for arm in ARMS[1:]}
    if pairs != report["comparisons"]:
        raise ValueError("published comparison differs from the fixed pairs")


def _audit_usage(directory: Path, row: dict[str, Any]) -> None:
    path = directory / "trace.jsonl"
    run = TraceRun.from_file(path, run_id=row["run_id"])
    usage = sweep.trace_usage(path)
    terminal = run.final()
    if (
        terminal is None
        or row["trace_sha256"] != sweep.sha(path)
        or row["status"] != run.status()
        or any(row[key] != value for key, value in usage.items())
        or any(row[key] != terminal.data[key] for key in ("steps", "tool_calls", "duration_ms"))
    ):
        raise ValueError(f"terminal usage evidence mismatch: {row['instance_id']}/{row['arm']}")


def _number(value: int | float | None, places: int = 0) -> str:
    return "未知" if value is None else f"{value:,.{places}f}"


def render(root: Path, *, snapshot: bytes | None = None) -> str:
    """Render one atomic checkpoint, leaving the execution and evidence untouched."""
    protocol = sweep.verify_protocol(root)
    selection = read_selection(root)
    verify_preflight(root, selection)
    checkpoint_bytes = (root / "report.json").read_bytes() if snapshot is None else snapshot
    report = json.loads(checkpoint_bytes)
    audit(root, report, selection, protocol)
    if report["source_tree_sha256"] != protocol["reproduction_hash"]:
        raise ValueError("report source hash differs from the verified source snapshot")

    rows = report["results"]
    lines = [
        "# M3 Lite20 配对消融报告",
        "",
        f"运行状态 **{report['status']}**",
        "",
        f"- 源码树 `{protocol['reproduction_hash']}`",
        f"- 协议 SHA-256 `{report['protocol_sha256']}`",
        f"- 报告快照 SHA-256 `{hashlib.sha256(checkpoint_bytes).hexdigest()}`",
        f"- Markdown 生成器 SHA-256 `{sweep.sha(Path(__file__))}`",
        f"- 独立判据 `{selection.official_commit}`",
        f"- 模型 `{protocol['model']}`",
        "",
        "| 组 | 已尝试 / 声明 | 已独立评分 | 确认通过 | 未运行 | 已知 Token | 完整 Token |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        summary = report["arms"][arm]
        lines.append(
            f"| {arm} | {summary['attempted']} / {summary['declared']} | "
            f"{summary['graded']} | {summary['passed']} | {summary['not_run']} | "
            f"{_number(summary['known_tokens'])} | {_number(summary['actual_total_tokens'])} |"
        )
    lines += [
        "",
        "| 组 | Agent p50 / p95 耗时（ms） | 耗时样本 | 平均步数 | 平均工具调用 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        summary = report["arms"][arm]
        lines.append(
            f"| {arm} | {_number(summary['latency_p50_ms'])} / "
            f"{_number(summary['latency_p95_ms'])} | {summary['latency_sample_count']} | "
            f"{_number(summary['avg_steps'], 1)} | {_number(summary['avg_tool_calls'], 1)} |"
        )
    lines += ["", "## 单变量配对", ""]
    for candidate in ARMS[1:]:
        pair = compare(rows, candidate)
        lines += [
            f"### {candidate}",
            "",
            f"声明 {pair['declared_pairs']} 对。配对结果 "
            + "、".join(f"{name} {count}" for name, count in sorted(pair["outcomes"].items()))
            + "。",
            "",
            f"- 用量齐备 {pair['pairs_with_complete_usage']} 对，平均 Token 差 "
            f"{_number(pair['mean_paired_token_delta'], 1)}。",
            f"- 耗时齐备 {pair['pairs_with_duration']} 对，平均耗时差 "
            f"{_number(pair['mean_paired_duration_delta_ms'], 1)} ms。",
            "",
        ]
    lines += ["## 触发与失败归因", ""]
    for arm in ARMS:
        summary = report["arms"][arm]
        reasons = ", ".join(f"{k} {v}" for k, v in sorted(summary["failure_reasons"].items()))
        lines.append(
            f"- `{arm}` 的裁剪步骤 {summary['pruned_result_steps']}，"
            f"完成前检查 {summary['completion_checks']}。失败及未评分分布 {reasons or '无'}。"
        )
    lines += [
        "",
        "耗时使用 Agent Loop 范围。差值使用候选组减去控制组。"
        "结果描述固定任务的一次重复，机制触发与独立通过分别计量。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(render(args.root.resolve()))  # noqa: T201 - Markdown CLI output


if __name__ == "__main__":
    main()
