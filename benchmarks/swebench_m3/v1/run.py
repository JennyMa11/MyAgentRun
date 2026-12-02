"""Run the frozen Lite20 pruning and completion Verification ablations."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from benchmarks.swebench_context.v1 import run as sweep
from benchmarks.swebench_context.v2.run import audit_attempt
from benchmarks.swebench_m3.v1.protocol import (
    criterion,
    freeze_inputs,
    read_selection,
    rehearse,
    schedule,
    verify_preflight,
)
from benchmarks.swebench_m3.v1.report import publish

from myagentrun.adapters import JsonlTraceWriter
from myagentrun.benchmark.public_swe import PublicStudyError, UsageModel, _capture_patch, write_json
from myagentrun.benchmark.swebench_smoke import (
    SmokeSelection,
    grade_patch,
    provider_factory,
    record_isolation,
    runtime_options,
)
from myagentrun.composition import RuntimeComponents, RuntimeOptions, build_local_runtime
from myagentrun.domain import AgentBudget
from myagentrun.evaluation import TraceError, TraceRun, classify_failure
from myagentrun.infrastructure.containers import DockerHost, DockerSandbox
from myagentrun.infrastructure.process import CommandPolicy, ProcessRunner
from myagentrun.ports import Model
from myagentrun.tools import GitTool, RunCommandTool, ShellTool


def runtime_policy(
    selection: SmokeSelection, repo: str, arm: str, runner: ProcessRunner
) -> tuple[RuntimeOptions, RuntimeComponents]:
    """Keep tool schemas identical, with either Context pruning or completion checks."""
    test = criterion(repo)
    verification = test if arm == "verification" else None
    options = replace(
        runtime_options(selection),
        context_strategy="summary_pruned" if arm == "context_pruning" else "summary",
        verification=verification,
        test_command=test.argv,
    )
    tools = (ShellTool(runner), GitTool(runner))
    components = RuntimeComponents(
        runner=runner,
        tools=tools
        if verification is not None
        else (
            *tools,
            RunCommandTool(
                "test", runner, test.argv, cwd=test.cwd, timeout_seconds=test.timeout_seconds
            ),
        ),
    )
    return options, components


async def execute_case(
    root: Path,
    row: dict[str, Any],
    selection: SmokeSelection,
    protocol: dict[str, Any],
    make_model: Callable[[], Model],
) -> None:
    task = next(item for item in selection.tasks if item.instance_id == row["instance_id"])
    directory = root / "runs" / row["arm"] / task.instance_id
    directory.mkdir(parents=True, exist_ok=False)
    row.update(status="running", run_id=uuid.uuid4().hex, evidence_directory=str(directory))
    write_json(
        directory / "attempt.json", {**row, "protocol_sha256": sweep.sha(root / "protocol.json")}
    )
    image = json.loads((root / "images.json").read_text())[task.instance_id]
    sources = Path(protocol["sources"])
    patch = directory / "model.patch"
    trace = directory / "trace.jsonl"
    try:
        async with DockerSandbox(DockerHost(), image=image, resources=sweep.RESOURCES) as box:
            await record_isolation(box, directory / "isolation.json")
            runner = box.runner("/testbed", CommandPolicy(sweep.COMMANDS))
            head = await runner.run(("git", "rev-parse", "HEAD"))
            if head.exit_code or head.stdout.strip() != task.base_commit:
                raise PublicStudyError("initial repository commit mismatch")
            options, components = runtime_policy(selection, task.repo, row["arm"], runner)
            runtime = build_local_runtime(
                workspace=directory,
                model=UsageModel(make_model()),
                budget=AgentBudget(
                    max_steps=selection.max_steps,
                    max_tool_calls=selection.max_tool_calls,
                    max_duration_seconds=selection.max_seconds,
                    max_tokens=selection.task_tokens,
                ),
                options=options,
                components=components,
            )
            unsubscribe = runtime.events.subscribe("*", JsonlTraceWriter(trace))
            try:
                topic = sources / "tasks" / task.instance_id / "problem_statement.md"
                result = await runtime.agent.run(topic.read_text(), run_id=row["run_id"])
                row.update(
                    status=result.status.value,
                    steps=result.steps,
                    tool_calls=result.tool_calls,
                    duration_ms=result.duration_ms,
                    failure_reason=result.failure_reason,
                )
                await _capture_patch(box, "/testbed", task.base_commit, patch)
            finally:
                unsubscribe()
                if runtime.close is not None:
                    await runtime.close()
        resolved = await grade_patch(
            task,
            image=image,
            sources=sources,
            patch=patch,
            output=directory / "verifier",
            evaluator=Path(protocol["evaluator"]),
            timeout_seconds=selection.verification_timeout_seconds,
        )
        write_json(
            directory / "sidecar.json",
            {
                "schema_version": "1.0",
                "case_id": task.instance_id,
                "arm": row["arm"],
                "run_id": row["run_id"],
                "criterion_source": selection.official_commit,
                "task_digest": task.task_digest,
                "patch_sha256": sweep.sha(patch),
                "resolved": resolved,
                "protocol_sha256": sweep.sha(root / "protocol.json"),
            },
        )
        row.update(success=resolved, evaluation_status="graded")
    except (OSError, RuntimeError, ValueError) as exc:
        if row["status"] == "running":
            row["status"] = "failed"
        row.update(
            evaluation_status="infrastructure_ungraded", infrastructure_error=type(exc).__name__
        )
    finally:
        row.update(sweep.trace_usage(trace))
        row["token_overrun"] = max(0, row["tokens"] - selection.task_tokens)
        _audit_row(root, row, protocol, trace)
        write_json(directory / "result.json", row)


def _audit_row(root: Path, row: dict[str, Any], protocol: dict[str, Any], path: Path) -> None:
    try:
        audit_attempt(row, protocol, root)
        trace = TraceRun.from_file(path, run_id=row["run_id"]) if path.exists() else None
    except (OSError, ValueError, KeyError, TraceError) as exc:
        row.update(
            success=None,
            unverified_verdict=row["success"],
            usage_audited=False,
            evaluation_status="evidence_unverified",
            infrastructure_error=type(exc).__name__,
        )
        return
    row["completion_checks"] = (
        len(trace.by_name("runtime_verification_completed")) if trace is not None else 0
    )
    diagnosis = classify_failure(
        status=row["status"],
        verified=row["success"],
        trace=trace,
        failure_reason=row.get("failure_reason"),
    )
    row["failure_category"] = diagnosis.category.value


async def prepare(root: Path, project: Path, evaluator: Path) -> None:
    selection = freeze_inputs(root, project, sweep.evaluator_path(evaluator))
    protocol = sweep.verify_protocol(root)
    await rehearse(root, selection, protocol)
    publish(root, protocol, schedule(selection), "prepared")


async def run(root: Path, credentials: Path) -> None:
    protocol = sweep.verify_protocol(root)
    selection = read_selection(root)
    verify_preflight(root, selection)
    rows = schedule(selection)
    with (root / "run_started.json").open("x") as claim:
        json.dump({"pid": os.getpid(), "protocol_sha256": sweep.sha(root / "protocol.json")}, claim)
    os.chdir(root / "reproduction")
    make_model = provider_factory(credentials, selection)
    status = "execution_complete"
    for row in rows:
        consumed = sum(r["tokens"] for r in rows if r["arm"] == row["arm"])
        if consumed + selection.task_tokens > protocol["nominal_tokens_per_arm"]:
            status = "stopped_nominal_budget"
            break
        sweep.verify_protocol(root)
        row["status"] = "running"
        publish(root, protocol, rows, "running")
        await execute_case(root, row, selection, protocol, make_model)
        publish(root, protocol, rows, "running")
        if not row.get("usage_audited") or row["unknown_usage_calls"]:
            status = "stopped_unresolved_evidence"
            break
    publish(root, protocol, rows, status)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path)
    parser.add_argument("--credentials-file", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        if args.evaluator is None:
            parser.error("prepare requires the independent evaluator")
        asyncio.run(prepare(root, Path.cwd().resolve(), args.evaluator))
    else:
        if args.credentials_file is None:
            parser.error("run requires the explicitly selected private credential store")
        if Path(__file__).resolve() != root / "reproduction/benchmarks/swebench_m3/v1/run.py":
            parser.error("run from the frozen source snapshot")
        asyncio.run(run(root, args.credentials_file.resolve()))


if __name__ == "__main__":
    main()
