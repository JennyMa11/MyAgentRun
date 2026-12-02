"""Contracts for the paired Lite20 experiment before any model calls."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from benchmarks.swebench_m3.v1.host_audit import audit_terminal_attempts
from benchmarks.swebench_m3.v1.protocol import ARMS, schedule
from benchmarks.swebench_m3.v1.render import audit
from benchmarks.swebench_m3.v1.report import compare, publish
from benchmarks.swebench_m3.v1.run import runtime_policy

from myagentrun.adapters import ScriptedModel
from myagentrun.benchmark.swebench_smoke import SmokeSelection
from myagentrun.composition import build_local_runtime
from myagentrun.domain import Event, ModelResponse, RunStatus
from myagentrun.infrastructure import ProcessResult

EXPECTED_CASES = 20


def _selection() -> SmokeSelection:
    path = Path(__file__).resolve().parents[3] / "benchmarks/swebench_lite/v1/selection.json"
    return SmokeSelection.model_validate_json(path.read_text())


@pytest.mark.parametrize(
    ("scenario", "expected_error"),
    [
        ("clean", None),
        ("live_container", "left its container"),
        ("secret", "provider credential detected"),
    ],
)
def test_host_audit_reports_terminal_attempts_only(
    tmp_path: Path, scenario: str, expected_error: str | None
) -> None:
    case = "fixture"
    arm = "control"
    directory = tmp_path / "runs" / arm / case
    directory.mkdir(parents=True)
    (directory / "isolation.json").write_text(json.dumps({"container": "completed-container"}))
    credential = b"synthetic-fixture-credential"
    content = credential if scenario == "secret" else b"bounded trace events"
    (directory / "trace.jsonl").write_bytes(content)
    report = {
        "results": [
            {"status": "finished", "arm": arm, "instance_id": case, "run_id": "run"},
            {"status": "running", "arm": arm, "instance_id": "active"},
        ]
    }
    active = {"completed-container"} if scenario == "live_container" else set()
    if expected_error is not None:
        with pytest.raises(ValueError, match=expected_error) as failure:
            audit_terminal_attempts(tmp_path, report, credential=credential, live_containers=active)
        assert credential.decode() not in str(failure.value)
        return
    assert audit_terminal_attempts(
        tmp_path, report, credential=credential, live_containers=active
    ) == [
        {
            "arm": arm,
            "case": case,
            "run_id": "run",
            "removed_containers": ["completed-container"],
            "files_checked": 2,
        }
    ]


def test_m3_pair_schedule_keeps_twenty_cases_and_unrun_rows() -> None:
    rows = schedule(_selection())
    assert Counter(row["arm"] for row in rows) == dict.fromkeys(ARMS, EXPECTED_CASES)
    for arm in ARMS[1:]:
        pair = compare(rows, arm)
        assert pair["declared_pairs"] == EXPECTED_CASES
        assert pair["outcomes"] == {"unscored": EXPECTED_CASES}
        assert pair["mean_paired_token_delta"] is None
        assert pair["mean_paired_duration_delta_ms"] is None


def test_m3_audit_rejects_scored_row_with_changed_container_isolation(tmp_path: Path) -> None:
    selection = _selection()
    rows = schedule(selection)
    row = rows[0]
    row.update(status="finished", run_id="fixture_run", success=False)
    protocol = {
        "reproduction_hash": "fixture",
        "nominal_tokens_per_arm": selection.total_tokens,
        "resources": {"memory_mb": 1024, "cpus": 1, "pids": 128},
    }
    (tmp_path / "protocol.json").write_text(json.dumps(protocol))
    image = "sha256:fixture"
    (tmp_path / "images.json").write_text(json.dumps({row["instance_id"]: image}))
    publish(tmp_path, protocol, rows, "running")
    report = json.loads((tmp_path / "report.json").read_text())
    directory = tmp_path / "runs" / row["arm"] / row["instance_id"]
    directory.mkdir(parents=True)
    (directory / "isolation.json").write_text(
        json.dumps(
            {"container": "fixture_container", "image": image, "mounts": [], "network": "bridge"}
        )
    )
    with pytest.raises(ValueError, match="container isolation evidence mismatch"):
        audit(tmp_path, report, selection, protocol)


@pytest.mark.asyncio
async def test_m3_changes_one_setting_and_preserves_the_model_tool_schema(tmp_path: Path) -> None:
    calls = []
    events: list[Event] = []

    class Runner:
        async def run(
            self, argv: tuple[str, ...], *, cwd: str = ".", timeout_seconds: float | None = None
        ) -> ProcessResult:
            calls.append((argv, cwd, timeout_seconds))
            return ProcessResult(argv, 0, "passed", "")

    async def observe(event: Event) -> None:
        events.append(event)

    selection = _selection()
    runner = Runner()
    control, _ = runtime_policy(selection, "sympy/sympy", "control", runner)
    features = {
        "control": control,
        "context_pruning": replace(control, context_strategy="summary_pruned"),
    }
    schemas = []
    for arm in ARMS:
        options, components = runtime_policy(selection, "sympy/sympy", arm, runner)
        if arm == "verification":
            assert options.verification is not None
            assert replace(options, verification=None) == control
        else:
            assert options == features[arm]
        model = ScriptedModel([ModelResponse("done")])
        workspace = tmp_path / arm
        workspace.mkdir()
        runtime = build_local_runtime(
            workspace=workspace, model=model, options=options, components=components
        )
        runtime.events.subscribe("*", observe)
        try:
            assert (await runtime.agent.run("task")).status is RunStatus.FINISHED
            schemas.append(model.requests[0].tools)
        finally:
            assert runtime.close is not None
            await runtime.close()
    assert schemas[0] == schemas[1] == schemas[2]
    assert {tool.name for tool in schemas[0]} == {"shell", "git", "test"}
    assert len(calls) == 1
    (check,) = [event for event in events if event.name == "runtime_verification_completed"]
    assert check.data["runtime_verification"] == "passed"
