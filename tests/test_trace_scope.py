"""Keep post-run reporting in the audit log and out of the agent's steps."""

from myagentrun.domain import REDACTED
from myagentrun.evaluation import (
    ScoringEvidence,
    TraceRecord,
    TraceRun,
    build_replay,
    diff_traces,
    latency_from_trace,
    score_harness,
    tool_latencies,
)
from myagentrun.evaluation.diagnostics import analyze_trace
from myagentrun.evaluation.diff import to_markdown
from myagentrun.evaluation.replay import to_markdown as render_replay


def test_cli_diff_after_finish_is_not_an_agent_action() -> None:
    model = TraceRecord(
        "model_call_completed", "r", 1, {"content": "done", "finish_reason": "stop"}
    )
    final = TraceRecord("run_finished", "r", 1, {"status": "finished"})
    diff = TraceRecord(
        "tool_call_completed", "r", 1, {"call_id": "final-diff", "tool": "git", "duration_ms": 12.0}
    )
    original = TraceRun.from_records((model, final))
    audited = TraceRun.from_records((model, final, diff))
    replay = build_replay(audited)
    assert replay.steps[0].state == "finish"
    assert replay.steps[0].tool_calls == ()
    assert replay.latency.tool_ms == 0
    assert diff_traces(original, audited).divergence_step is None
    assert audited.by_name("tool_call_completed") == (diff,)


def test_incomplete_trace_keeps_repeated_calls_in_original_order() -> None:
    a = TraceRecord("tool_call_completed", "r", 1, {"tool": "read_file"})
    b = TraceRecord("tool_call_completed", "r", 1, {"tool": "git"})
    trace = TraceRun.from_records((a, b, a))
    assert trace.steps()[0].tool_names == ("read_file", "git", "read_file")
    assert build_replay(trace).status == "unknown"
    assert build_replay(trace).to_json()["token_usage_complete"] is False


def test_summary_and_decision_receipts_do_not_hide_each_others_gaps() -> None:
    pending = TraceRecord("model_call_started", "r", 1, {"purpose": "context_summary"})
    decision = TraceRecord("model_call_completed", "r", 1, {"input_tokens": 3, "output_tokens": 5})
    final = TraceRecord("run_finished", "r", 1, {"status": "finished"})
    full = TraceRun.from_records((decision, final))
    partial = TraceRun.from_records((pending, decision, final))
    replay = build_replay(partial)
    metrics = score_harness(partial).measurements
    assert metrics["model_calls"] == 2
    assert metrics["unknown_usage_calls"] == replay.to_json()["unknown_usage_calls"] == 1
    assert replay.to_json()["token_usage_complete"] is False
    assert replay.tokens == (3, 5, 0)
    assert "known subtotal" in render_replay(replay)
    comparison = diff_traces(full, partial)
    assert comparison.to_json()["left_token_usage_complete"] is True
    assert comparison.to_json()["right_token_usage_complete"] is False
    assert "known subtotals" in to_markdown(comparison)
    assert "+0.0%" not in to_markdown(comparison)


def test_replay_keeps_terminal_unknown_count_and_rejects_invalid_token_values() -> None:
    invalid = TraceRecord(
        "model_call_failed",
        "r",
        1,
        {"input_tokens": -3, "output_tokens": 2.5, "cached_input_tokens": 4},
    )
    final = TraceRecord("run_finished", "r", 1, {"status": "failed", "unknown_usage_calls": 2})
    trace = TraceRun.from_records((invalid, final, TraceRecord("model_call_started", "r", 2)))
    replay = build_replay(trace)
    assert replay.tokens == trace.total_tokens() == (0, 0, 0)
    assert replay.to_json()["unknown_usage_calls"] == 2
    assert replay.to_json()["token_usage_complete"] is False
    assert "known subtotal" in render_replay(replay)


def test_post_run_reporting_never_changes_trajectory_metrics() -> None:
    terminal = TraceRecord("run_finished", "r", 1, {"status": "finished", "tool_calls": 0})
    diff = TraceRecord(
        "tool_call_completed", "r", 1, {"tool": "git", "status": "failed", "duration_ms": 12.0}
    )
    audited = TraceRun.from_records((terminal, diff))
    assert score_harness(audited) == score_harness(TraceRun.from_records((terminal,)))
    assert latency_from_trace(audited).tool_ms == 0
    assert tool_latencies(audited) == ()
    assert audited.records[-1] is diff


def test_all_model_calls_count_once_and_main_response_remains_visible() -> None:
    summary = TraceRecord(
        "model_call_completed",
        "r",
        1,
        {
            "purpose": "context_summary",
            "input_tokens": 43,
            "output_tokens": 5,
            "cached_input_tokens": 7,
            "duration_ms": 4.0,
            "content": "summary",
        },
    )
    decision = TraceRecord(
        "model_call_completed",
        "r",
        1,
        {"content": "done", "input_tokens": 13, "output_tokens": 2, "duration_ms": 7.0},
    )
    final = TraceRecord("run_finished", "r", 1, {"status": "finished"})
    original = TraceRun.from_records((decision, final))
    with_summary = TraceRun.from_records((summary, decision, final))
    replay = build_replay(with_summary)
    assert replay.steps[0].model_content == "done"
    assert replay.steps[0].model_ms == 11
    assert replay.tokens == with_summary.total_tokens() == (56, 7, 7)
    difference = diff_traces(original, with_summary)
    assert difference.steps[0].token_delta == difference.token_delta == 48
    assert score_harness(with_summary).measurements["total_tokens"] == 63


def test_unpaired_step_still_contributes_its_token_delta() -> None:
    first = TraceRecord("model_call_completed", "r", 1, {"input_tokens": 18})
    failed = TraceRecord("model_call_failed", "r", 2, {"input_tokens": 12, "usage_known": False})
    short, long = TraceRun.from_records((first,)), TraceRun.from_records((first, failed))
    assert diff_traces(short, long).steps[-1].token_delta == 12
    assert diff_traces(long, short).steps[-1].token_delta == -12


def _patch_trace(call_id: str, replacement: str, *, status: str = "succeeded") -> TraceRun:
    return TraceRun.from_records(
        (
            TraceRecord(
                "tool_call_started",
                "r",
                1,
                {
                    "call_id": call_id,
                    "tool": "patch_file",
                    "arguments": {"path": "code.py", "replacement": replacement},
                },
            ),
            TraceRecord(
                "tool_call_completed",
                "r",
                1,
                {"call_id": call_id, "tool": "patch_file", "status": status},
            ),
            TraceRecord("run_finished", "r", 2, {"status": "finished"}),
        )
    )


def test_diff_locates_different_patches_without_rendering_arguments_or_call_ids() -> None:
    left = _patch_trace("id1", "private-patch-one")
    right = _patch_trace("id2", "private-patch-two")
    difference = diff_traces(left, right)
    assert difference.divergence_step == 1
    assert "arguments" in str(difference.divergence_kind)
    assert "private-patch" not in to_markdown(difference)
    assert "private-patch" not in str(difference.to_json())
    assert diff_traces(left, _patch_trace("id3", "private-patch-one")).divergence_step is None
    hidden = diff_traces(left, _patch_trace("id4", REDACTED))
    assert hidden.divergence_step is None
    assert "step-for-step equivalent" not in to_markdown(hidden)
    denied = diff_traces(left, _patch_trace("id5", "private-patch-one", status="denied"))
    assert denied.divergence_step == 1
    assert "status" in str(denied.divergence_kind)


def test_passing_artifact_after_budget_is_not_reported_as_a_normal_finish() -> None:
    trace = TraceRun.from_records(
        (TraceRecord("run_finished", "r", 2, {"status": "budget_exhausted"}),)
    )
    evidence = ScoringEvidence(run_id="r", source="independent checks", task_success=True)
    report = analyze_trace(trace, evidence=evidence)
    assert report["outcome"] == {"loop_status": "budget_exhausted", "verified_success": True}
    findings = report["findings"]
    assert isinstance(findings, list)
    assert {f["code"] for f in findings if isinstance(f, dict)} == {
        "budget_exhausted",
        "verification_passed_after_interruption",
    }
