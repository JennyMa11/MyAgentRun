"""Contracts for evidence-backed trace diagnostics."""

import json
from pathlib import Path

import pytest

from myagentrun.evaluation.diagnostics import analyze_trace
from myagentrun.evaluation.harness_metrics import ScoringBudget, ScoringEvidence
from myagentrun.evaluation.tracefile import TraceRecord, TraceRun


def test_diagnosis_links_repeated_failures_and_independent_outcome() -> None:
    trace = TraceRun.from_records(
        (
            TraceRecord("context_built", "r", 1, {"estimated_tokens": 100}),
            TraceRecord(
                "tool_call_started",
                "r",
                1,
                {"call_id": "a", "arguments": {"path": "private-path"}},
            ),
            TraceRecord(
                "tool_call_completed",
                "r",
                1,
                {"call_id": "a", "tool": "read_file", "status": "timed_out"},
            ),
            TraceRecord("context_built", "r", 2, {"estimated_tokens": 150, "omitted_messages": 1}),
            TraceRecord(
                "tool_call_started",
                "r",
                2,
                {"call_id": "b", "arguments": {"path": "private-path"}},
            ),
            TraceRecord(
                "tool_call_completed",
                "r",
                2,
                {"call_id": "b", "tool": "read_file", "status": "timed_out", "attempt": 2},
            ),
            TraceRecord(
                "model_call_completed",
                "r",
                3,
                {"input_tokens": 120, "output_tokens": 5, "content": "private-answer"},
            ),
            TraceRecord("run_finished", "r", 3, {"status": "finished"}),
            TraceRecord("tool_call_completed", "r", 3, {"status": "failed"}),
        ),
        path=Path("run.jsonl"),
    )
    evidence = ScoringEvidence(
        run_id="r",
        source="held-out tests",
        task_success=False,
        budget=ScoringBudget(max_steps=100),
    )
    report = json.loads(json.dumps(analyze_trace(trace, evidence=evidence)))
    assert report["outcome"]["verified_success"] is False
    assert report["context"]["estimated_token_growth_ratio"] == 0.5
    assert report["metrics"]["measurements"]["tool_calls"] == 2
    findings = {finding["code"]: finding for finding in report["findings"]}
    assert findings["repeated_failed_action"]["evidence"]["step_id"] == 2
    assert findings["tool_timeout"]["count"] == 2
    assert findings["automatic_tool_retry"]["count"] == 1
    assert "finished_verification_failed" in findings
    assert "token_budget_overrun" not in findings
    assert "private-" not in str(report)
    with pytest.raises(ValueError, match="does not match"):
        analyze_trace(trace, evidence=ScoringEvidence(run_id="other", source="tests"))


def test_incomplete_trace_preserves_unknowns_and_successful_retests() -> None:
    trace = TraceRun.from_records(
        (
            TraceRecord("model_call_started", "r", 1),
            TraceRecord("tool_call_started", "r", 1, {"call_id": "a", "arguments": {}}),
            TraceRecord("tool_call_completed", "r", 1, {"call_id": "a", "status": "succeeded"}),
            TraceRecord("tool_call_started", "r", 2, {"call_id": "b", "arguments": {}}),
            TraceRecord("tool_call_completed", "r", 2, {"call_id": "b", "status": "succeeded"}),
        ),
    )
    report = json.loads(json.dumps(analyze_trace(trace)))
    assert report["outcome"]["verified_success"] is None
    assert report["context"]["estimated_token_growth_ratio"] is None
    assert {finding["code"] for finding in report["findings"]} == {
        "incomplete_trace",
        "unknown_token_usage",
    }


def test_repetition_requires_visible_arguments_for_each_step() -> None:
    records: list[TraceRecord] = []
    for step_id, value in enumerate(("one", "two", "[REDACTED]", "[REDACTED]"), start=1):
        records.extend(
            (
                TraceRecord(
                    "tool_call_started",
                    "r",
                    step_id,
                    {"call_id": "reused-id", "arguments": {"value": value}},
                ),
                TraceRecord(
                    "tool_call_completed",
                    "r",
                    step_id,
                    {"call_id": "reused-id", "tool": "read_file", "status": "failed"},
                ),
            )
        )
    report = json.loads(json.dumps(analyze_trace(TraceRun.from_records(tuple(records)))))
    rate = report["metrics"]["rates"]["repeated_failed_action_rate"]
    assert rate == {"numerator": 0, "denominator": 2, "eligible": 4, "coverage": 0.5, "value": 0.0}


def _visible(step: int, attempt: int, verdict: str, criterion: str = "public-v1") -> TraceRecord:
    return TraceRecord(
        "runtime_verification_completed",
        "r",
        step,
        {
            "attempt": attempt,
            "runtime_verification": verdict,
            "criterion_version": criterion,
            "command_sha256": "a" * 64,
        },
    )


def _feedback() -> TraceRecord:
    return TraceRecord(
        "session_message_committed",
        "r",
        1,
        {
            "message": {
                "role": "user",
                "name": "extension_feedback",
                "content": "private-repair-text",
            }
        },
    )


def _edit(status: str = "succeeded") -> TraceRecord:
    return TraceRecord(
        "tool_call_completed",
        "r",
        2,
        {"tool": "patch_file", "status": status, "result": {"path": "private-file"}},
    )


def test_visible_recheck_counts_only_observed_feedback_and_edit_and_cites_disagreement() -> None:
    trace = TraceRun.from_records(
        (
            _visible(1, 1, "failed"),
            _feedback(),
            _edit(),
            _visible(3, 2, "passed"),
            TraceRecord("run_finished", "r", 3, {"status": "finished"}),
            _visible(4, 3, "error"),
        )
    )
    evidence = ScoringEvidence(run_id="r", source="held out", task_success=False)
    report = json.loads(json.dumps(analyze_trace(trace, evidence=evidence)))
    assert report["runtime_verification"] == {
        "attempts": 2,
        "failed_checks": 1,
        "feedback_messages": 1,
        "rechecks": 1,
        "passes_after_edit": 1,
        "last_verdict": "passed",
        "last_step_id": 3,
    }
    assert report["outcome"] == {"loop_status": "finished", "verified_success": False}
    finding = next(f for f in report["findings"] if f["code"] == "visible_pass_independent_failure")
    assert finding["evidence"] == {
        "record_index": 4,
        "event": "runtime_verification_completed",
        "step_id": 3,
    }
    assert "private-" not in str(report)
    without_evidence = json.loads(json.dumps(analyze_trace(trace)))
    assert without_evidence["outcome"]["verified_success"] is None
    assert not any(
        f["code"] == "visible_pass_independent_failure" for f in without_evidence["findings"]
    )


def test_ordinary_tests_and_missing_evidence_never_imply_a_finish_check() -> None:
    trace = TraceRun.from_records(
        (
            TraceRecord(
                "tool_call_completed",
                "r",
                1,
                {"tool": "test", "status": "succeeded", "result": {"exit_code": 0}},
            ),
        )
    )
    report = json.loads(json.dumps(analyze_trace(trace)))
    assert report["runtime_verification"]["attempts"] == 0
    assert report["runtime_verification"]["last_verdict"] is None
    assert report["runtime_verification"]["last_step_id"] is None


@pytest.mark.parametrize(
    ("events", "rechecks"),
    [
        ((_edit(), _visible(3, 2, "passed")), 1),
        ((_feedback(), _edit("failed"), _visible(3, 2, "passed")), 1),
        ((_feedback(), _edit(), _visible(3, 2, "passed", "different")), 0),
        ((_feedback(), _edit(), _visible(3, 3, "passed")), 0),
        ((_feedback(), _edit(), _visible(3, 2, "error")), 1),
    ],
)
def test_a_repair_cannot_be_inferred_from_a_recheck_alone(
    events: tuple[TraceRecord, ...], rechecks: int
) -> None:
    trace = TraceRun.from_records((_visible(1, 1, "failed"), *events))
    progress = json.loads(json.dumps(analyze_trace(trace)))["runtime_verification"]
    assert progress["rechecks"] == rechecks
    assert progress["passes_after_edit"] == 0


@pytest.mark.parametrize(
    "name", ["loop_guard_triggered", "loop_guard_stopped", "model_call_failed"]
)
def test_recovery_diagnostics_point_to_the_event_without_its_body(name: str) -> None:
    trace = TraceRun.from_records(
        (TraceRecord(name, "r", 3, {"code": "invalid_stream_frame", "error": "private-frame"}),)
    )
    report = json.loads(json.dumps(analyze_trace(trace)))
    code = "invalid_stream_frame" if name == "model_call_failed" else name
    item = next(f for f in report["findings"] if f["code"] == code)
    assert item["evidence"]["step_id"] == 3
    assert "private-frame" not in str(report)
