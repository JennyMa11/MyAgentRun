"""Check the public example, its trace and the results shown in the README."""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from myagentrun.evaluation import ScoringEvidence, TraceRun
from myagentrun.evaluation.diagnostics import analyze_trace

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_quickstart_matches_project_python_requirement() -> None:
    root = EXAMPLES.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    minimum = project["requires-python"].removeprefix(">=")
    assert f"Python {minimum} 或更高版本" in (root / "README.md").read_text(encoding="utf-8"), (
        "README Python requirement must match pyproject.toml"
    )


@pytest.mark.e2e
def test_verification_demo_exercises_four_real_outcomes_and_trace_tools(tmp_path: Path) -> None:
    output = tmp_path / "demo"
    command = [
        sys.executable,
        str(EXAMPLES / "verification_demo.py"),
        "--output",
        str(output),
    ]
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path)}

    def run(args: list[str]) -> str:
        return subprocess.run(
            args,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout

    rendered = run(command)
    assert "finished_wrong" in rendered
    assert "budget_correct" in rendered
    assert "uv run --offline myagentrun trace diff" in rendered
    overview = (output / "report.md").read_text()
    assert "独立验收通过 2/4" in overview
    assert "第 3 步" in overview
    assert "本地进程" in overview
    assert str(tmp_path) not in overview
    report = json.loads((output / "report.json").read_text())
    assert report["model"]["label"] == "scripted"
    assert report["verification"]["by_status"] == {
        "finished": {"passed": 1, "failed": 1, "unverified": 0},
        "budget_exhausted": {"passed": 1, "failed": 1, "unverified": 0},
    }
    assert report["aggregate"]["success_rate"] == 0.25
    assert report["verification"]["task_success_rate"]["value"] == 0.5
    rows = {item["task_id"]: item for item in report["results"]}
    assert len({row["run_id"] for row in rows.values()}) == 4
    trace_command = [sys.executable, "-m", "myagentrun", "trace"]
    for key, row in rows.items():
        path = Path(row["trace_path"])
        events = [json.loads(line) for line in path.read_text().splitlines()]
        visible = [
            event["data"]["result"]["exit_code"]
            for event in events
            if event["name"] == "tool_call_completed" and event["data"]["tool"] == "test"
        ]
        assert visible == [1, 0]
        assert all("hidden_check.py" not in json.dumps(event) for event in events)
        assert f"(traces/{key}.jsonl)" in overview
        assert f"(evidence/{key}.json)" in overview
        report = json.loads(
            run([*trace_command, "analyze", str(path), "--evidence", row["evidence_path"]])
        )
        assert report["outcome"]["loop_status"] == row["status"]
        assert report["outcome"]["verified_success"] is row["verified_success"]
        codes = {item["code"] for item in report["findings"]}
        if key == "finished_wrong":
            assert "finished_verification_failed" in codes
        if key == "budget_correct":
            assert "verification_passed_after_interruption" in codes
    diff = json.loads(
        run(
            [
                *trace_command,
                "diff",
                rows["finished_wrong"]["trace_path"],
                rows["finished_correct"]["trace_path"],
                "--json",
            ]
        )
    )
    assert diff["divergence_step"] == 3
    assert "arguments" in diff["divergence_kind"]
    assert "return start" not in json.dumps(diff)
    previous = (output / "report.json").read_bytes()
    with pytest.raises(subprocess.CalledProcessError):
        run(command)
    assert (output / "report.json").read_bytes() == previous


@pytest.mark.e2e
def test_docker_demo_rejects_unpinned_tags_before_creating_results(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / "verification_demo.py"), "--docker-image", "python:latest"],
        cwd=tmp_path,
        env={"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 2
    assert "sha256" in result.stderr
    assert not (tmp_path / "benchmark-results").exists()


@pytest.mark.e2e
def test_finish_check_demo_distinguishes_repaired_proposals_from_explicit_tests(
    tmp_path: Path,
) -> None:
    output = tmp_path / "recovery"
    execution = subprocess.run(
        [
            sys.executable,
            str(EXAMPLES / "verification_demo.py"),
            "--finish-checks",
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        env={"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert execution.returncode == 0, execution.stderr
    summary = (output / "report.md").read_text()
    assert "完成前检查" in summary
    assert "第 3 步" in summary
    assert "独立验收通过 2/4" in summary
    assert str(tmp_path) not in summary
    data = json.loads((output / "report.json").read_text())
    assert data["model"]["finish_checks"]
    assert len(data["results"]) == 4
    readme = (EXAMPLES.parent / "README.md").read_text(encoding="utf-8")
    statuses = {"finished": "正常结束", "budget_exhausted": "预算耗尽"}
    verdicts = {True: "通过", False: "未通过"}
    expected = [
        f"| `{row['task_id']}` | {statuses[row['status']]} | {verdicts[row['verified_success']]} |"
        for row in data["results"]
    ]
    assert [line for line in readme.splitlines() if line.startswith("| `")] == expected, (
        "README results must match the offline verification demo"
    )
    for row in data["results"]:
        saved = Path(row["trace_path"])
        assert "hidden_check.py" not in saved.read_text()
        trace = TraceRun.from_file(saved)
        evidence = ScoringEvidence.from_file(Path(row["evidence_path"]))
        report = json.loads(json.dumps(analyze_trace(trace, evidence=evidence)))
        checks = report["runtime_verification"]
        assert row["verified_success"] is row["task_id"].endswith("_correct")
        if row["status"] == "finished":
            assert checks["attempts"] == 2
            assert checks["feedback_messages"] == 1
            assert checks["passes_after_edit"] == 1
            assert checks["last_step_id"] == 4
            assert "start must be included" in saved.read_text()
        else:
            assert row["status"] == "budget_exhausted"
            assert checks["attempts"] == 0
            assert checks["last_verdict"] is None
        codes = {f["code"] for f in report["findings"]}
        assert ("visible_pass_independent_failure" in codes) is (row["task_id"] == "finished_wrong")
