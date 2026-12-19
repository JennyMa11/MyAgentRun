"""Independent artifact grading through the public benchmark runner."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from myagentrun.adapters import ScriptedModel
from myagentrun.benchmark import (
    BenchmarkError,
    BenchmarkManifest,
    BenchmarkReport,
    BenchmarkRunner,
    BenchmarkTask,
    TaskMetrics,
)
from myagentrun.benchmark.hashes import frozen_tree_digest
from myagentrun.cli import main
from myagentrun.composition import LocalRuntime, RuntimeOptions, build_local_runtime
from myagentrun.domain import AgentBudget, ModelRequest, ModelResponse, ToolCall
from myagentrun.evaluation import ScoringEvidence, TraceRun, score_harness

_CHECK = """import json
from pathlib import Path
assert not Path("other.txt").exists()
assert not Path("inputs/other.txt").exists()
assert not Path(".myagentrun").exists()
value = Path("inputs/src/value.txt").read_text(encoding="utf-8")
print(json.dumps({"passed": value == "fixed"}))
"""
_ALLOWED = frozenset({Path(sys.executable).name})


def _task(root: Path, code: str = _CHECK) -> BenchmarkTask:
    source, overlay = root / "fixture", root / "verifier"
    (source / "src").mkdir(parents=True)
    (source / "src/value.txt").write_text("broken")
    (source / "other.txt").write_text("irrelevant")
    (source / "check.py").write_text("raise RuntimeError('wrong checker')")
    overlay.mkdir()
    (overlay / "check.py").write_text(code)
    return BenchmarkTask(
        "correct",
        "repair value.txt",
        source,
        (sys.executable, "-I", "-B", "check.py"),
        budget=AgentBudget(max_steps=2),
        verification_overlay=overlay,
        verification_inputs=("src/value.txt",),
    )


def _runtime(workspace: Path, task: BenchmarkTask) -> LocalRuntime:
    assert (workspace / "check.py").read_text().startswith("raise RuntimeError")
    patch = ToolCall(
        "patch",
        "patch_file",
        {
            "path": "src/value.txt",
            "expected": "broken",
            "replacement": "wrong" if task.task_id.startswith("wrong") else "fixed",
        },
    )
    responses = [ModelResponse(tool_calls=(patch,))]
    if task.task_id.endswith("-budget"):
        read = ToolCall("read", "read_file", {"path": "src/value.txt"})
        responses.append(ModelResponse(tool_calls=(read,)))
    elif not task.task_id.endswith("-error"):
        responses.append(ModelResponse(content="done"))
    return build_local_runtime(
        workspace=workspace,
        model=ScriptedModel(responses),
        budget=task.budget,
        options=RuntimeOptions(allow_write=True),
    )


def _runner(root: Path) -> BenchmarkRunner:
    return BenchmarkRunner(_runtime, root / "out", verification_allowlist=_ALLOWED)


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_artifacts_are_graded_separately_from_loop_status(tmp_path: Path) -> None:
    task = _task(tmp_path)
    ids = ("correct", "wrong", "correct-budget", "wrong-budget", "correct-error")
    manifest = BenchmarkManifest("matrix", "1.0", tuple(replace(task, task_id=k) for k in ids))
    report = await _runner(tmp_path).run(manifest, verify_incomplete=True)
    rows = report.results
    assert [(row.status, row.verified_success, row.success) for row in rows] == [
        ("finished", True, True),
        ("finished", False, False),
        ("budget_exhausted", True, False),
        ("budget_exhausted", False, False),
        ("failed", True, False),
    ]
    assert report.aggregate()["success_rate"] == 1 / 5
    assert rows[2].failure_type == "budget_exhausted"
    assert rows[2].failure_layer == "harness"
    assert rows[4].failure_type == "failed"
    assert rows[1].failure_type == "verification_failed"
    assert rows[1].verifier_exit_code == 0
    summary = json.loads(report.to_json())["verification"]
    assert summary["task_success_rate"] == {
        "numerator": 3,
        "denominator": 5,
        "eligible": 5,
        "coverage": 1,
        "value": 3 / 5,
    }
    assert summary["by_status"] == {
        "finished": {"passed": 1, "failed": 1, "unverified": 0},
        "budget_exhausted": {"passed": 1, "failed": 1, "unverified": 0},
        "failed": {"passed": 1, "failed": 0, "unverified": 0},
    }
    assert summary["finished_but_failed"] == 1
    assert summary["passed_after_interruption"] == 2
    assert "| budget_exhausted | 1 | 1 | 0 |" in report.to_markdown()
    assert len({row.run_id for row in rows}) == len(ids)
    for row in rows:
        assert row.verification_mode == "artifacts"
        assert row.verifier_ms is not None
        assert row.verifier_ms > 0
        assert row.evidence_path is not None
        evidence = ScoringEvidence.from_file(Path(row.evidence_path))
        trace = TraceRun.from_file(Path(row.trace_path))
        assert evidence.run_id == row.run_id
        assert evidence.case_id == row.task_id
        assert evidence.task_success == row.verified_success
        assert "sha256:" in evidence.source
        assert (
            score_harness(trace, evidence=evidence).rates["task_success_rate"].value
            == row.verified_success
        )
        assert "irrelevant" not in await asyncio.to_thread(Path(row.evidence_path).read_text)
    with pytest.raises(ValueError, match="run_id"):
        score_harness(TraceRun.from_file(Path(rows[0].trace_path)), evidence=evidence)
    assert (task.workspace / "src/value.txt").read_text() == "broken"


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_partial_grading_requires_opt_in_and_independent_inputs(tmp_path: Path) -> None:
    partial = replace(_task(tmp_path), task_id="correct-budget")
    skipped = await _runner(tmp_path).run_one(partial)
    assert skipped.status == "budget_exhausted"
    assert skipped.verifier_exit_code is skipped.verified_success is skipped.verifier_ms is None
    assert skipped.verification_error == "not_requested"
    with pytest.raises(BenchmarkError, match="verification_inputs"):
        await _runner(tmp_path).run_one(
            replace(partial, verification_inputs=None), verify_incomplete=True
        )


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_visible_tests_are_never_promoted_to_independent_evidence(tmp_path: Path) -> None:
    visible = replace(
        _task(tmp_path),
        verification_inputs=None,
        verification_overlay=None,
        success_argv=(sys.executable, "-I", "-c", "pass"),
    )
    row = await _runner(tmp_path).run_one(visible)
    assert row.success
    assert row.verifier_exit_code == 0
    assert row.verified_success is None
    assert row.verification_mode == "workspace"
    assert row.evidence_path is None
    report = BenchmarkReport("workspace", "1", (row,))
    summary = json.loads(report.to_json())["verification"]
    assert summary["by_status"]["finished"]["unverified"] == 1
    assert summary["task_success_rate"] == {
        "numerator": 0,
        "denominator": 0,
        "eligible": 1,
        "coverage": 0,
        "value": None,
    }


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "error"),
    [
        ('print(\'{"passed": "false"}\')', "verification_invalid_result"),
        ('print(\'{"passed": true, "ignored": 5}\')', "verification_invalid_result"),
        ("print('{\"passed\": true}'); raise SystemExit(1)", "verification_error"),
        ("""print('{"passed": false, "passed": true}')""", "verification_invalid_result"),
        ('raise RuntimeError("bad verifier")', "verification_error"),
        ("import time; time.sleep(10)", "verification_timeout"),
    ],
)
async def test_broken_verifiers_supply_no_artifact_verdict(
    tmp_path: Path, code: str, error: str
) -> None:
    task = _task(tmp_path, code)
    if error == "verification_timeout":
        task = replace(task, timeout_seconds=0.1)
    result = await _runner(tmp_path).run_one(task)
    assert result.verified_success is None
    assert result.success is False
    assert result.verification_error == result.failure_type == error
    assert result.failure_layer == "environment"
    assert result.evidence_path is not None
    assert ScoringEvidence.from_file(Path(result.evidence_path)).task_success is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_verifier_denial_is_not_an_incorrect_patch(tmp_path: Path) -> None:
    denied = BenchmarkRunner(_runtime, tmp_path / "out", verification_allowlist=frozenset())
    task = _task(tmp_path)
    result = await denied.run_one(task)
    assert result.verified_success is result.verifier_exit_code is None
    assert result.verification_error == "verification_denied"
    assert result.failure_layer == "environment"


@pytest.mark.parametrize(
    "name",
    [
        "../outside",
        "/x",
        ".",
        "src/../x",
        "C:/escape",
        ".env",
        ".GiT/config",
        "src/.git/HEAD",
        ".myagentrun/traces",
        "sub\\file",
        "a//b",
    ],
)
@pytest.mark.asyncio
async def test_invalid_artifact_spec_fails_before_model_work(tmp_path: Path, name: str) -> None:
    task = replace(_task(tmp_path), verification_inputs=(name,))
    with pytest.raises(BenchmarkError, match="verification_inputs"):
        await _runner(tmp_path).run_one(task)
    assert not (tmp_path / "out").exists()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_linked_or_missing_artifacts_never_reach_the_verifier(tmp_path: Path) -> None:
    task = _task(tmp_path)
    outside = tmp_path / "outside"
    outside.write_text("private")
    (task.workspace / "link").symlink_to(outside)
    (task.workspace / "alias").symlink_to(task.workspace / "src", target_is_directory=True)
    for name in ("link", "alias/value.txt", "missing"):
        result = await _runner(tmp_path).run_one(replace(task, verification_inputs=(name,)))
        assert result.verification_error == "verification_input_failed"
        assert result.verifier_exit_code is result.verified_success is None
    assert outside.read_text() == "private"


def test_manifest_requires_explicit_nonempty_verification_inputs(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    task = {
        "id": "repair",
        "workspace": "fixture",
        "goal": "fix",
        "verification_overlay": "verifier",
        "success_argv": ["python", "check.py"],
        "verification_inputs": ["src/value.txt"],
    }
    path.write_text(json.dumps({"name": "bench", "tasks": [task]}))
    assert BenchmarkManifest.from_file(path).tasks[0].verification_inputs == ("src/value.txt",)
    task["verification_inputs"] = []
    path.write_text(json.dumps({"name": "bench", "tasks": [task]}))
    with pytest.raises(BenchmarkError):
        BenchmarkManifest.from_file(path)


def test_empty_report_retains_unknown_evidence_coverage() -> None:
    summary = json.loads(BenchmarkReport("empty", "1", ()).to_json())["verification"]
    assert summary["task_success_rate"]["coverage"] is None
    assert summary["task_success_rate"]["value"] is None
    assert summary["by_status"] == {}


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_async_cancellation_preserves_the_trace_and_never_launches_a_checker(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "started"
    task = _task(tmp_path, f"from pathlib import Path; Path({str(marker)!r}).touch()")

    class CancelledModel:
        async def complete(self, request: ModelRequest) -> ModelResponse:
            del request
            raise asyncio.CancelledError

    def cancel(workspace: Path, task: BenchmarkTask) -> LocalRuntime:
        return build_local_runtime(
            workspace=workspace,
            model=CancelledModel(),
            options=RuntimeOptions(),
            budget=task.budget,
        )

    out = tmp_path / "out"
    runner = BenchmarkRunner(cancel, out, verification_allowlist=_ALLOWED)
    with pytest.raises(asyncio.CancelledError):
        await runner.run_one(task, verify_incomplete=True)
    assert TraceRun.from_file(out / "traces/correct.jsonl").status() == "cancelled"
    assert not marker.exists()


@pytest.mark.asyncio
async def test_inputs_require_a_separate_held_out_verifier_tree(tmp_path: Path) -> None:
    task = _task(tmp_path)
    for overlap in (None, task.workspace, task.workspace / "src"):
        with pytest.raises(BenchmarkError, match="verification_overlay"):
            await _runner(tmp_path).run_one(replace(task, verification_overlay=overlap))
    assert not (tmp_path / "out").exists()


@pytest.mark.e2e
def test_scripted_benchmark_cli_uses_independent_protocol_and_retains_legacy_exit_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    task = _task(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "responses.json").write_text(
        json.dumps(
            [
                {
                    "tool_calls": [
                        {
                            "name": "patch_file",
                            "call_id": "fix",
                            "arguments": {
                                "path": "src/value.txt",
                                "expected": "broken",
                                "replacement": "fixed",
                            },
                        }
                    ]
                }
            ]
        )
    )
    manifest = {
        "name": "test",
        "tasks": [
            {
                "id": "partial",
                "workspace": "fixture",
                "goal": "fix",
                "success_argv": list(task.success_argv),
                "verification_inputs": ["src/value.txt"],
                "verification_overlay": "verifier",
                "budget": {"max_steps": 1},
                "response_script": "responses.json",
            }
        ],
    }
    (tmp_path / "bench.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "benchmark",
                "bench.json",
                "--provider",
                "scripted",
                "--verify-command",
                Path(sys.executable).name,
                "--verify-incomplete",
                "--output",
                "record.json",
            ]
        )
    assert exc.value.code == 1
    assert "| budget_exhausted | 1 | 0 | 0 |" in capsys.readouterr().out
    row = json.loads((tmp_path / "record.jsonl").read_text())
    assert row["verified_success"] is True
    assert row["success"] is False
    assert row["run_id"] == json.loads(Path(row["evidence_path"]).read_text())["run_id"]


@pytest.mark.e2e
def test_rendered_archive_keeps_checked_denominator_and_rejects_stale_totals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    task = TaskMetrics(
        task_id="repair",
        success=False,
        status="budget_exhausted",
        steps=1,
        tokens=5,
        cost_usd=0.0,
        tool_calls=1,
        latency_ms=10.0,
        failure_type="budget_exhausted",
        verifier_exit_code=0,
        trace_path="run.jsonl",
        verified_success=True,
        failure_layer="harness",
        failure_category="budget_exhausted",
    )
    missing = replace(task, run_index=1, verified_success=None, verifier_exit_code=None)
    report = BenchmarkReport("partial", "1.0", (task, missing))
    archive = tmp_path / "report.json"
    archive.write_text(report.to_json())
    with pytest.raises(SystemExit) as exit_info:
        main(["report", str(archive)])
    assert exit_info.value.code == 0
    rendered = capsys.readouterr().out
    assert "| budget_exhausted | 1 | 0 | 1 |" in rendered
    assert "Graded 1 of 2 runs" in rendered
    saved = json.loads(archive.read_text())
    saved["verification"]["by_status"]["budget_exhausted"]["passed"] = 2
    archive.write_text(json.dumps(saved))
    with pytest.raises(SystemExit) as invalid:
        main(["report", str(archive)])
    assert invalid.value.code != 0


@pytest.mark.e2e
@pytest.mark.asyncio
@pytest.mark.parametrize("pin", [True, False])
async def test_criterion_must_stay_frozen_until_grading(tmp_path: Path, *, pin: bool) -> None:
    task = _task(tmp_path)
    assert task.verification_overlay is not None
    checker = task.verification_overlay / "check.py"
    if pin:
        task = replace(task, verification_commit=frozen_tree_digest(task.verification_overlay))

    def swap_after_preflight(workspace: Path, task: BenchmarkTask) -> LocalRuntime:
        checker.write_text("""print('{"passed": true}')""")
        return _runtime(workspace, task)

    runner = BenchmarkRunner(
        swap_after_preflight, tmp_path / "out", verification_allowlist=_ALLOWED
    )
    row = await runner.run_one(task)
    assert row.verification_error == "verification_changed"
    assert row.verifier_exit_code is row.verified_success is None
    assert row.success is False


@pytest.mark.parametrize("name", ["../escape", "nested/path", "task.run1", "/absolute"])
def test_programmatic_task_names_must_be_safe_for_trace_and_evidence_paths(
    tmp_path: Path,
    name: str,
) -> None:
    task = replace(_task(tmp_path), task_id=name)
    with pytest.raises(BenchmarkError, match="task id"):
        BenchmarkRunner._validate_manifest(BenchmarkManifest("invalid", "1", (task,)))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_inputs_exclude_hard_links_and_oversized_files(tmp_path: Path) -> None:
    task = _task(tmp_path)
    (task.workspace / "oversized").write_bytes(b"x" * 256_001)

    def link_in_runtime(workspace: Path, task: BenchmarkTask) -> LocalRuntime:
        (workspace / "hard").hardlink_to(workspace / "other.txt")
        return _runtime(workspace, task)

    runner = BenchmarkRunner(link_in_runtime, tmp_path / "out", verification_allowlist=_ALLOWED)
    for name in ("oversized", "hard"):
        result = await runner.run_one(replace(task, verification_inputs=(name,)))
        assert result.verification_error == "verification_input_failed"
        assert result.verifier_exit_code is None


def test_ambiguous_run_bound_evidence_cannot_report_a_pass(tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    path.write_text('{"run_id":"run","source":"check","task_success":false,"task_success":true}')
    with pytest.raises(ValueError, match="cannot read valid scoring evidence"):
        ScoringEvidence.from_file(path)
