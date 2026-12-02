"""End-to-end benchmark runner test with an executable success criterion."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from myagentrun.adapters import ModelAdapterError, ScriptedModel
from myagentrun.benchmark import (
    BenchmarkManifest,
    BenchmarkReport,
    BenchmarkRunner,
    BenchmarkTask,
)
from myagentrun.composition import LocalRuntime, RuntimeOptions, build_local_runtime
from myagentrun.domain import ModelRequest, ModelResponse, ToolCall
from myagentrun.evaluation import TraceRun


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_benchmark_runs_agent_in_copied_workspace(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "value.txt").write_text("broken\n", encoding="utf-8")
    output = tmp_path / "results"
    task = BenchmarkTask(
        "repair-value",
        "change broken to fixed",
        fixture,
        (
            sys.executable,
            "-c",
            "from pathlib import Path; "
            "raise SystemExit(Path('value.txt').read_text() != 'fixed\\n')",
        ),
    )
    manifest = BenchmarkManifest("smoke", "1.0", (task,))
    closed = []

    def factory(workspace: Path, benchmark_task: BenchmarkTask) -> LocalRuntime:
        del benchmark_task
        model = ScriptedModel(
            [
                ModelResponse(
                    tool_calls=(
                        ToolCall(
                            "patch",
                            "patch_file",
                            {"path": "value.txt", "expected": "broken", "replacement": "fixed"},
                        ),
                    )
                ),
                ModelResponse(content="done"),
            ]
        )
        runtime = build_local_runtime(
            workspace=workspace,
            model=model,
            options=RuntimeOptions(allow_write=True),
        )
        close_runtime = runtime.close
        assert close_runtime is not None

        async def close() -> None:
            await close_runtime()
            closed.append(workspace)

        return replace(runtime, close=close)

    runner = BenchmarkRunner(
        factory,
        output,
        verification_allowlist=frozenset({Path(sys.executable).name}),
    )
    report = await runner.run(manifest)

    assert len(closed) == 1
    assert report.aggregate()["success_rate"] == 1.0
    assert report.results[0].success is True
    trace_exists = await asyncio.to_thread(Path(report.results[0].trace_path).is_file)
    assert trace_exists


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_repeats_are_recorded_and_aggregated(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "value.txt").write_text("broken\n", encoding="utf-8")
    output = tmp_path / "results"
    task = BenchmarkTask(
        "repair-value",
        "change broken to fixed",
        fixture,
        (
            sys.executable,
            "-c",
            "from pathlib import Path; "
            "raise SystemExit(Path('value.txt').read_text() != 'fixed\\n')",
        ),
    )
    manifest = BenchmarkManifest("repeated", "2.0", (task,))

    def factory(workspace: Path, benchmark_task: BenchmarkTask) -> LocalRuntime:
        del benchmark_task
        model = ScriptedModel(
            [
                ModelResponse(
                    tool_calls=(
                        ToolCall(
                            "patch",
                            "patch_file",
                            {"path": "value.txt", "expected": "broken", "replacement": "fixed"},
                        ),
                    )
                ),
                ModelResponse(content="done"),
            ]
        )
        return build_local_runtime(
            workspace=workspace,
            model=model,
            options=RuntimeOptions(allow_write=True),
        )

    runner = BenchmarkRunner(
        factory,
        output,
        verification_allowlist=frozenset({Path(sys.executable).name}),
        repeats=3,
        model={"label": "test-model", "pricing": {"input_usd_per_million": 3.0}},
    )
    report = await runner.run(manifest)

    aggregate = report.aggregate()
    assert aggregate["tasks"] == 1
    assert aggregate["runs"] == 3
    assert [result.run_index for result in report.results] == [0, 1, 2]
    assert {result.model for result in report.results} == {"test-model"}
    assert report.repeat_variance()["repeated_tasks"] == 1.0
    assert report.repeat_variance()["success_spread"] == 0.0
    assert aggregate["cost_per_success_usd"] == 0.0


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_every_run_carries_a_taxonomy_and_latency_breakdown(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "value.txt").write_text("broken\n", encoding="utf-8")
    output = tmp_path / "results"
    task = BenchmarkTask(
        "repair-value",
        "change broken to fixed",
        fixture,
        (
            sys.executable,
            "-c",
            "from pathlib import Path; "
            "raise SystemExit(Path('value.txt').read_text() != 'fixed\\n')",
        ),
    )
    manifest = BenchmarkManifest("classified", "2.0", (task,))

    def factory(workspace: Path, benchmark_task: BenchmarkTask) -> LocalRuntime:
        del benchmark_task
        model = ScriptedModel(
            [
                ModelResponse(content="I am done without changing anything."),
            ]
        )
        return build_local_runtime(
            workspace=workspace,
            model=model,
            options=RuntimeOptions(allow_write=True),
        )

    runner = BenchmarkRunner(
        factory,
        output,
        verification_allowlist=frozenset({Path(sys.executable).name}),
    )
    report = await runner.run(manifest)
    metrics = report.results[0]

    assert metrics.success is False
    assert metrics.failure_type == "verification_failed"
    assert metrics.failure_category == "verification_failed"
    assert metrics.failure_layer == "agent"
    assert metrics.harness_ms > 0.0
    assert report.failure_layer_counts() == {
        "success": 0,
        "harness": 0,
        "agent": 1,
        "environment": 0,
    }
    assert "## Outcome by layer" in report.to_markdown()


def test_a_report_without_recorded_conditions_omits_the_key() -> None:
    """Absent is not the same claim as "no model".

    Reports written before the conditions block existed must stay readable, so
    the key is omitted rather than written as null — a reader can then tell
    "this run did not record its model" apart from "this run had none".
    """
    report = BenchmarkReport("smoke", "2.0", ())

    assert "model" not in json.loads(report.to_json())
    assert "## Model and rate card" not in report.to_markdown()


def test_a_report_records_the_model_and_the_rate_card_it_was_priced_with() -> None:
    """A cost number without its tariff is not a measurement.

    The rate card and the thinking flag are the two conditions a cost or
    accuracy figure depends on, and both used to live only in the shell command
    that produced the report.
    """
    conditions: dict[str, object] = {
        "label": "deepseek-flash",
        "pricing": {"cached_input_usd_per_million": 0.003, "input_usd_per_million": 0.15},
        "profile": {"profile": "deepseek", "temperature_effective": True, "thinking": False},
    }
    report = BenchmarkReport("mini-dsh-repo", "2.0", (), model=conditions)

    assert json.loads(report.to_json())["model"] == conditions

    markdown = report.to_markdown()
    assert "## Model and rate card" in markdown
    # Nested facts are flattened one level, so the two that decide whether a
    # quoted cost is meaningful are readable without parsing a JSON blob.
    assert "- `pricing.input_usd_per_million`: 0.15" in markdown
    assert "- `profile.thinking`: false" in markdown
    assert "- `profile.temperature_effective`: true" in markdown


def test_repo_manifest_is_provider_only_and_has_no_response_scripts() -> None:
    manifest = BenchmarkManifest.from_file(Path("benchmarks/repo/manifest.json"))

    assert manifest.name == "mini-dsh-repo"
    assert len(manifest.tasks) == 6
    assert {task.category for task in manifest.tasks} == {
        "repo-bug-fix",
        "repo-callsite",
        "repo-test-repair",
        "repo-feature",
        "repo-config",
        "repo-error-recovery",
    }
    for task in manifest.tasks:
        assert task.response_script is None, "a canned response would measure the script"
        assert task.workspace.is_dir()
        assert task.success_argv
        assert task.repo_commit is not None
        assert task.repo_commit.startswith("sha256:")


# --- Held-out verification ---------------------------------------------------
#
# The `repo` suite verifies by re-running the tests the agent could read and edit,
# so it measures compliance with visible tests rather than correctness against a
# specification -- which is why it saturates at 100%.  A `verification_overlay`
# copies verifier files over the workspace *after* the agent finishes and *before*
# the success command runs, so the criterion is one the agent never saw.
#
# The three properties below are the whole contract, and each is separately
# breakable: an overlay applied before the run is readable and editable; one
# applied after verification is decorative; one that is declared but missing
# silently degrades the task back to the weak criterion it was meant to replace.


@dataclass
class _MalformedResponseModel:
    """Fails the way the OpenAI-compatible adapter does on unusable tool arguments.

    `ScriptedModel` cannot express this: running out of responses raises its own
    uncoded error, so the code that decides the layer never appears.  What is under
    test is the runner's classification, and it must not depend on which adapter
    raised -- only on what the adapter said.
    """

    async def complete(self, request: ModelRequest) -> ModelResponse:
        del request
        raise ModelAdapterError(
            "model returned invalid tool arguments for shell", code="invalid_tool_arguments"
        )


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_a_malformed_model_response_is_reported_in_the_agent_layer(
    tmp_path: Path,
) -> None:
    """A response the runtime cannot use is the model's failure, not the network's.

    The adapter raises `ModelAdapterError` for a provider outage and for a model that
    emitted malformed tool arguments alike, and the runner filed both under
    `environment` -- the layer a reader takes to mean "not the model's fault".  A real
    hard-suite run failed exactly this way and was briefly read as a provider hiccup,
    which is the second time a real-model run has exposed a classification defect that
    a scripted model cannot reach.
    """
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "value.txt").write_text("broken\n", encoding="utf-8")
    task = BenchmarkTask(
        "malformed-response",
        "fix value.txt",
        fixture,
        (sys.executable, "-c", "raise SystemExit(1)"),
    )

    def factory(workspace: Path, benchmark_task: BenchmarkTask) -> LocalRuntime:
        del benchmark_task
        return build_local_runtime(
            workspace=workspace,
            model=_MalformedResponseModel(),
            options=RuntimeOptions(allow_write=True),
        )

    runner = BenchmarkRunner(
        factory,
        tmp_path / "out",
        verification_allowlist=frozenset({Path(sys.executable).name}),
    )
    report = await runner.run(BenchmarkManifest("malformed", "2.1", (task,)))
    metrics = report.results[0]

    assert metrics.status == "failed"
    assert metrics.failure_category == "model_reasoning_failure"
    assert metrics.failure_layer == "agent"
    assert report.failure_layer_counts()["environment"] == 0

    # The raw reason stays in the trace, code and all: the layer is a summary, and the
    # summary is only trustworthy if the detail behind it is still readable.
    trace = await asyncio.to_thread(TraceRun.from_file, Path(metrics.trace_path))
    assert "ModelAdapterError[invalid_tool_arguments]" in (trace.failure_reason() or "")
