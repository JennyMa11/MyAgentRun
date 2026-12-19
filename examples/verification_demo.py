"""Run a trusted, offline code repair with two patches and two stopping conditions."""

from __future__ import annotations

import argparse
import asyncio
import re
import shlex
import sys
import tempfile
from functools import partial
from pathlib import Path

from myagentrun.adapters import ScriptedModel
from myagentrun.benchmark import (
    BenchmarkManifest,
    BenchmarkReport,
    BenchmarkRunner,
    BenchmarkTask,
    TaskIsolation,
    TaskMetrics,
)
from myagentrun.benchmark.hashes import frozen_tree_digest
from myagentrun.composition import LocalRuntime, RuntimeOptions, build_local_runtime
from myagentrun.domain import AgentBudget, JsonValue, ModelRequest, ModelResponse, ToolCall
from myagentrun.domain.verification import VerificationConfig
from myagentrun.evaluation import ScoringEvidence, TraceRun, diff_traces, score_harness
from myagentrun.evaluation.diagnostics import analyze_trace
from myagentrun.infrastructure.containers import DockerHost
from myagentrun.infrastructure.process import LOCAL_IMAGE_ID

_SOURCE = """def contains(start: int, end: int, now: int) -> bool:
    return start < now <= end
"""
_VISIBLE = """from runpy import run_path

contains = run_path("window.py")["contains"]
if not contains(10, 20, 10) or not contains(10, 20, 15):
    raise SystemExit(1)
"""
# Only these fixed scripts and the fixed patches below are executed locally.
# For untrusted code use an OS-isolated worker for both testing and grading.
_HELD_OUT = """import json
from runpy import run_path

contains = run_path("inputs/window.py")["contains"]
cases = [(10, 20, 9, False), (10, 20, 10, True), (10, 20, 15, True),
         (10, 20, 20, False), (10, 20, 21, False), (7, 7, 7, False)]
passed = all(contains(start, end, now) is expected for start, end, now, expected in cases)
print(json.dumps({"passed": passed}))
"""
_CASES = ("finished_wrong", "finished_correct", "budget_wrong", "budget_correct")


def _manifest(root: Path, image: str | None, *, finish_checks: bool) -> BenchmarkManifest:
    python = ("python" if image else sys.executable, "-I", "-B")
    isolation = TaskIsolation(
        sandbox_backend="docker" if image else "local",
        allow_shell=True,
        allowed_commands=(Path(python[0]).name,),
    )
    fixture, verifier = root / "fixture", root / "verifier"
    fixture.mkdir()
    verifier.mkdir()
    (fixture / "window.py").write_text(_SOURCE, encoding="utf-8")
    visible = _VISIBLE
    if finish_checks:
        visible = visible.replace(
            "SystemExit(1)", 'SystemExit("AssertionError: start must be included")'
        )
    (fixture / "visible.py").write_text(visible, encoding="utf-8")
    (verifier / "hidden_check.py").write_text(_HELD_OUT, encoding="utf-8")
    tasks = tuple(
        BenchmarkTask(
            task_id=case,
            goal="Fix contains() to include the start and exclude the end of the interval.",
            workspace=fixture,
            repo_commit=frozen_tree_digest(fixture),
            test_argv=(*python, "visible.py"),
            success_argv=(*python, "hidden_check.py"),
            verification_overlay=verifier,
            verification_commit=frozen_tree_digest(verifier),
            verification_inputs=("window.py",),
            verification_image=image,
            isolation=isolation,
            timeout_seconds=10,
            budget=AgentBudget(max_steps=5, max_tool_calls=5, max_duration_seconds=30),
        )
        for case in _CASES
    )
    return BenchmarkManifest("interval_repair", "1.1" if finish_checks else "1.0", tasks)


class _FeedbackScript(ScriptedModel):
    """Emit the fixed patch only after the extension actually delivered feedback."""

    async def complete(self, request: ModelRequest) -> ModelResponse:
        response = await super().complete(request)
        if any(call.name == "patch_file" for call in response.tool_calls) and not any(
            message.name == "extension_feedback" and "start must be included" in message.content
            for message in request.messages
        ):
            raise RuntimeError("missing visible failure feedback before the edit")
        return response


def _runtime(workspace: Path, task: BenchmarkTask, *, finish_checks: bool) -> LocalRuntime:
    end_test = "< end" if task.task_id.endswith("_correct") else "<= end"
    patch: dict[str, JsonValue] = {
        "path": "window.py",
        "expected": "return start < now <= end",
        "replacement": f"return start <= now {end_test}",
    }

    def call(tool: ToolCall) -> ModelResponse:
        return ModelResponse(tool_calls=(tool,), finish_reason="tool_calls")

    if task.test_argv is None:
        raise ValueError("expected a fixed visible command")
    read = call(ToolCall("read", "read_file", {"path": "window.py"}))
    edit = call(ToolCall("edit", "patch_file", patch))
    review = call(ToolCall("review", "read_file", {"path": "window.py"}))
    proposal = ModelResponse(content="Ready for verification.")
    exhausted = task.task_id.startswith("budget_")
    # The two interrupted scripts run the same command themselves but make no proposal.
    model: ScriptedModel
    if finish_checks and not exhausted:
        model = _FeedbackScript([read, proposal, edit, proposal], measure_input_tokens=True)
    else:
        model = ScriptedModel(
            [
                read,
                call(ToolCall("before", "test", {})),
                edit,
                call(ToolCall("after", "test", {})),
                review if exhausted else ModelResponse(content="The visible tests pass."),
            ],
            measure_input_tokens=True,
        )
    return build_local_runtime(
        workspace=workspace,
        model=model,
        budget=task.budget,
        options=RuntimeOptions(
            allow_write=True,
            allow_shell=True,
            allowed_commands=frozenset(task.isolation.allowed_commands),
            sandbox_backend=task.isolation.sandbox_backend,
            docker_image=task.verification_image or RuntimeOptions().docker_image,
            test_command=task.test_argv,
            verification=VerificationConfig(task.test_argv, "interval_visible_v1")
            if finish_checks
            else None,
            enabled_tools=frozenset({"read_file", "patch_file", "test"}),
        ),
    )


def _inspect(row: TaskMetrics, *, finish_checks: bool) -> TraceRun:
    trace = TraceRun.from_file(Path(row.trace_path))
    if row.verification_error:
        raise RuntimeError(f"{row.task_id}: {row.verification_error}")
    if row.evidence_path is None:
        raise RuntimeError(f"Missing evidence for {row.task_id}")
    evidence = ScoringEvidence.from_file(Path(row.evidence_path))
    metrics = score_harness(trace, evidence=evidence)
    tests = [
        call.data.get("result")
        for call in trace.by_name("tool_call_completed")
        if call.data.get("tool") == "test"
    ]
    exits = [result.get("exit_code") for result in tests if isinstance(result, dict)]
    if exits != [1, 0] or trace.status() != row.status or evidence.case_id != row.task_id:
        raise RuntimeError(f"Unexpected test or trace data for {row.task_id}")
    measured = metrics.rates["task_success_rate"].value
    if measured is None or measured != row.verified_success:
        raise RuntimeError(f"Unverified result for {row.task_id}")
    status = "finished" if row.task_id.startswith("finished_") else "budget_exhausted"
    if row.status != status or row.verified_success != row.task_id.endswith("_correct"):
        raise RuntimeError(f"Unexpected repair outcome for {row.task_id}")
    if finish_checks:
        checks = analyze_trace(trace, evidence=evidence)["runtime_verification"]
        proposed = status == "finished"
        if not isinstance(checks, dict) or (checks["attempts"], checks["passes_after_edit"]) != (
            (2, 1) if proposed else (0, 0)
        ):
            raise RuntimeError(f"Unexpected finish-check sequence for {row.task_id}")
    return trace


def _overview(report: BenchmarkReport, step: int, image: str | None, *, finish_checks: bool) -> str:
    rate = report.verification_summary().rate
    success = sum(row.success for row in report.results)
    backend = f"Docker · `{image}`" if image else "本地进程 · 仅限可信脚本"
    lines = [
        "# 时间窗口修复的四种运行结果",
        "",
        f"修改后可见测试全部通过 · 独立验收通过 {rate.numerator}/{rate.denominator} · "
        f"正常结束且验收通过 {success}/{rate.eligible}",
        "",
        f"固定脚本模型 · 每次最多 5 步 · {backend}",
        "",
        "函数应包含起点、排除终点。两种修改都能通过只检查起点和区间内部的可见测试。"
        "独立测试还检查终点、空区间和区间外取值。",
        "",
        "| 运行记录 | 终点 | 停止原因 | 独立判据 | 运行耗时 | 验收耗时 |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ]
    for row in report.results:
        if row.verifier_ms is None or (image and not row.verifier_isolation):
            raise RuntimeError(f"Missing grader measurements for {row.task_id}")
        endpoint = "排除" if row.task_id.endswith("_correct") else "包含"
        verdict = "通过" if row.verified_success else "未通过"
        lines.append(
            f"| [{row.task_id}](traces/{row.task_id}.jsonl) | {endpoint} | `{row.status}` | "
            f"[{verdict}](evidence/{row.task_id}.json) | {row.latency_ms:.1f} ms | "
            f"{row.verifier_ms:.1f} ms |"
        )
    lines += ["", f"两种修改在第 {step} 步首次分歧。"]
    if finish_checks:
        lines += [
            "",
            "两次正常结束的运行在第 2 步提出完成。完成前检查发现起点错误。"
            "脚本模型收到失败反馈后修改文件。第 4 步复测通过。只有一份补丁通过了独立验收。",
            "",
            "另两次运行主动执行了相同的可见测试。预算耗尽前都没有提出完成。"
            "这两次的完成前检查触发次数均为 0。验收器仍单独检查交付的文件。",
        ]
    else:
        lines.append(
            "第 5 步时一组返回答案。另一组再次读取文件后用完了最后一步。"
            "运行时保留预算耗尽记录。验收器单独检查已交付的文件。"
        )
    lines += [
        "",
        "点击运行记录可查看工具调用、权限决策与终态。点击判据可查看对应 run_id 和文件摘要。"
        "四个样例仅用于检查评测流程。",
        "",
        "[完整报告](report.json) · [逐次结果](results.jsonl)",
        "",
    ]
    return "\n".join(lines)


async def run_demo(output: Path, image: str | None = None, *, finish_checks: bool = False) -> None:
    """Run the native benchmark, validate the traces and keep the evidence for replay."""
    with tempfile.TemporaryDirectory(prefix="myagentrun-case-") as temporary:
        manifest = _manifest(Path(temporary), image, finish_checks=finish_checks)
        runner = BenchmarkRunner(
            partial(_runtime, finish_checks=finish_checks),
            output,
            verification_allowlist=frozenset(manifest.tasks[0].isolation.allowed_commands),
            model={"label": "scripted", "finish_checks": finish_checks},
        )
        report = await runner.run(manifest, verify_incomplete=True)
    (output / "report.json").write_text(report.to_json() + "\n", encoding="utf-8")

    print("修复半开区间 [start, end)  ·  固定脚本模型  ·  每次最多 5 步")
    if finish_checks:
        print("完成前检查只在 finished 两例触发。budget 两例由模型主动执行可见测试。")
    print("case               visible tests   loop                 held-out")
    traces = {}
    for row in report.results:
        traces[row.task_id] = _inspect(row, finish_checks=finish_checks)
        verdict = "passed" if row.verified_success else "failed"
        print(f"{row.task_id:18} failed → passed  {row.status:20} {verdict}")
    difference = diff_traces(traces["finished_wrong"], traces["finished_correct"])
    if difference.divergence_step is None:
        raise RuntimeError("The trace comparison could not locate the patch difference")
    (output / "report.md").write_text(
        _overview(report, difference.divergence_step, image, finish_checks=finish_checks),
        encoding="utf-8",
    )
    print(f"\n两种补丁首次分歧在第 {difference.divergence_step} 步 · {difference.divergence_kind}")
    print("实际验收结果见", output / "report.md")
    print("对比修改和核对证据可直接运行")
    print(
        "  uv run --offline myagentrun trace diff",
        shlex.quote(str(traces["finished_wrong"].path)),
        shlex.quote(str(traces["finished_correct"].path)),
    )
    case = "finished_wrong" if finish_checks else "budget_correct"
    print(
        "  uv run --offline myagentrun trace analyze",
        shlex.quote(str(traces[case].path)),
        "--evidence",
        shlex.quote(str(output / f"evidence/{case}.json")),
    )


async def _check_image(image: str) -> None:
    if not re.fullmatch(LOCAL_IMAGE_ID, image):
        raise ValueError("provide the local image ID (sha256: followed by 64 lowercase hex digits)")
    result = await DockerHost().run(("docker", "image", "inspect", "--format", "{{.Id}}", image))
    if result.timed_out or result.exit_code or result.stdout.strip() != image:
        raise ValueError("local image unavailable, refusing to pull or run on the host")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="a new directory for reports and traces")
    parser.add_argument("--docker-image", help="a local Python image ID for tools and grading")
    parser.add_argument(
        "--finish-checks",
        action="store_true",
        help="require visible failure feedback before the two finish scripts repair",
    )
    args = parser.parse_args()
    if args.docker_image is not None:
        try:
            asyncio.run(_check_image(args.docker_image))
        except (OSError, ValueError) as error:
            parser.error(str(error))
    destination = args.output
    if destination is None:
        parent = Path("benchmark-results")
        parent.mkdir(exist_ok=True)
        destination = Path(tempfile.mkdtemp(prefix="verification-", dir=parent))
    else:
        try:
            destination.mkdir(mode=0o700, parents=True)
        except FileExistsError:
            parser.error("choose a new output directory to preserve existing evidence")
    asyncio.run(
        run_demo(destination.resolve(), args.docker_image, finish_checks=args.finish_checks)
    )
