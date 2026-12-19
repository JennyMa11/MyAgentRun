"""Recovery must leave a valid conversation and respect work already performed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from myagentrun.adapters import ScriptedModel
from myagentrun.application.local_policy import LocalPlanState, RepetitionGuard
from myagentrun.composition import RuntimeOptions, build_local_runtime
from myagentrun.domain import (
    AgentBudget,
    ErrorInfo,
    Event,
    FailureCategory,
    Message,
    ModelResponse,
    Role,
    RunStatus,
    ToolCall,
    ToolObservation,
    ToolStatus,
)
from myagentrun.evaluation import TraceRun, classify_failure
from myagentrun.evaluation.tracefile import TraceRecord


def _reads(count: int) -> tuple[ToolCall, ...]:
    return tuple(ToolCall(str(i), "read_file", {"path": "sample"}) for i in range(count))


def _check_round(messages: tuple[Message, ...], count: int) -> None:
    start = next(i for i, m in enumerate(messages) if m.tool_calls)
    results = messages[start + 1 : start + 1 + count]
    assert [m.role for m in results] == [Role.TOOL] * count
    assert [m.tool_call_id for m in results] == [str(i) for i in range(count)]


@pytest.mark.asyncio
@pytest.mark.e2e
async def test_recovery_waits_for_the_whole_batch_and_session_remains_resumable(
    tmp_path: Path,
) -> None:
    (tmp_path / "sample").write_text("data")
    model = ScriptedModel(
        [ModelResponse(tool_calls=_reads(4)), ModelResponse("done"), ModelResponse("resumed")]
    )
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=model,
        options=RuntimeOptions(
            context_strategy="budget", local_first_enabled=True, reflection_enabled=True
        ),
    )
    result = await runtime.agent.run("inspect")
    assert result.status is RunStatus.FINISHED, result.failure_reason
    for messages in (result.history, model.requests[1].messages):
        _check_round(messages, 4)
        assert [m.name for m in messages].count("recovery_hint") == 1
    resumed = await runtime.agent.run("continue", prior_history=result.history)
    assert resumed.answer == "resumed"
    assert all(m.name != "recovery_hint" for m in model.requests[-1].messages)


@pytest.mark.asyncio
@pytest.mark.e2e
async def test_old_mid_batch_hint_is_reordered_only_in_the_restored_view(tmp_path: Path) -> None:
    hint = Message(Role.SYSTEM, "try another approach", name="recovery_hint")
    prior = (
        Message(Role.SYSTEM, "old"),
        Message(Role.USER, "read"),
        Message(Role.ASSISTANT, "", tool_calls=_reads(2)),
        Message(Role.TOOL, "one", name="read_file", tool_call_id="0"),
        hint,
        Message(Role.TOOL, "two", name="read_file", tool_call_id="1"),
    )
    model = ScriptedModel([ModelResponse("resumed")])
    runtime = build_local_runtime(
        workspace=tmp_path, model=model, options=RuntimeOptions(context_strategy="budget")
    )
    result = await runtime.agent.run("continue", prior_history=prior)
    assert result.answer == "resumed"
    _check_round(result.history, 2)
    assert result.history.count(hint) == 1
    assert prior[4] is hint


@pytest.mark.asyncio
@pytest.mark.e2e
async def test_budget_interruption_does_not_inject_a_hint_or_replay_an_action(
    tmp_path: Path,
) -> None:
    (tmp_path / "sample").write_text("data")
    model = ScriptedModel([ModelResponse(tool_calls=_reads(4)), ModelResponse("resumed")])
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=model,
        budget=AgentBudget(max_tool_calls=3),
        options=RuntimeOptions(context_strategy="budget", local_first_enabled=True),
    )
    result = await runtime.agent.run("read")
    assert result.status is RunStatus.BUDGET_EXHAUSTED
    assert all(m.name != "recovery_hint" for m in result.history)
    assert result.tool_calls == 3
    resumed = await runtime.agent.run("continue", prior_history=result.history)
    assert resumed.answer == "resumed"
    assert resumed.tool_calls == 0
    _check_round(resumed.history, 4)
    interrupted = next(m for m in resumed.history if m.tool_call_id == "3")
    assert json.loads(interrupted.content)["error"]["code"] == "interrupted"


@pytest.mark.asyncio
@pytest.mark.e2e
async def test_unrelated_edit_does_not_unlock_finish_and_matching_repair_does(
    tmp_path: Path,
) -> None:
    (tmp_path / "a").write_text("before")
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        "miss",
                        "patch_file",
                        {"path": "./a", "expected": "old", "replacement": "final"},
                    ),
                    ToolCall("other", "write_file", {"path": "b", "content": "other"}),
                )
            ),
            ModelResponse("premature"),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        "fix",
                        "patch_file",
                        {"path": "a", "expected": "before", "replacement": "final"},
                    ),
                )
            ),
            ModelResponse("repaired"),
        ]
    )
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=model,
        options=RuntimeOptions(
            context_strategy="sliding", sliding_window=1, local_first_enabled=True, allow_write=True
        ),
    )
    result = await runtime.agent.run("fix both")
    assert result.answer == "repaired"
    assert result.tool_calls == 3
    assert (tmp_path / "a").read_text() == "final"
    assert (tmp_path / "b").read_text() == "other"
    plans = [
        json.loads(next(m.content for m in r.messages if m.name == "plan_state"))
        for r in model.requests[1:]
    ]
    assert plans[0]["unresolved_edits"] == {"a": "patch_mismatch"}
    assert plans[1]["unresolved_edit"]
    assert plans[2]["unresolved_edits"] == {}
    assert plans[2]["modified_files"] == ["b", "a"]


def test_plan_keeps_failing_check_until_that_command_passes() -> None:
    plan = LocalPlanState("repair")
    test = ToolCall("test", "shell", {"argv": ["pytest", "a"]})
    plan.observe(
        test,
        ToolObservation(
            "test",
            "shell",
            ToolStatus.SUCCEEDED,
            result={"exit_code": 1, "stderr": "AssertionError: failed"},
        ),
    )
    for unrelated in (
        ToolCall("read", "read_file", {"path": "a"}),
        ToolCall("edit", "patch_file", {"path": "a"}),
        ToolCall("other", "shell", {"argv": ["pytest", "b"]}),
    ):
        plan.observe(
            unrelated,
            ToolObservation(
                unrelated.call_id, unrelated.name, ToolStatus.SUCCEEDED, result={"exit_code": 0}
            ),
        )
        assert "shell: AssertionError" in json.loads(plan.render())["blockers"]
    plan.observe(
        test, ToolObservation("test", "shell", ToolStatus.SUCCEEDED, result={"exit_code": 0})
    )
    assert not plan.blockers
    assert plan.current_step == "finish"


@pytest.mark.asyncio
@pytest.mark.e2e
async def test_missing_different_files_is_not_a_repeated_failure(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            *(
                ModelResponse(tool_calls=(ToolCall(str(i), "read_file", {"path": f"missing-{i}"}),))
                for i in range(6)
            ),
            ModelResponse("not found"),
        ]
    )
    runtime = build_local_runtime(
        workspace=tmp_path, model=model, options=RuntimeOptions(local_first_enabled=True)
    )
    result = await runtime.agent.run("look for available files")
    assert result.answer == "not found"
    assert all(m.name != "recovery_hint" for m in result.history)


def test_file_recovery_and_new_diagnostics_reset_failure_evidence() -> None:
    guard = RepetitionGuard()
    call = ToolCall("c", "read_file", {"path": "a"})
    for _ in range(3):
        failed = ToolObservation(
            "c", "read_file", ToolStatus.FAILED, error=ErrorInfo("file_not_found", "missing")
        )
        assert guard.observe(call, failed) == "continue"
        assert (
            guard.observe(
                call,
                ToolObservation("c", "read_file", ToolStatus.SUCCEEDED, result={"content": "data"}),
            )
            == "continue"
        )
    test = ToolCall("t", "test", {})
    for n in range(6):
        check = ToolObservation(
            "t",
            "test",
            ToolStatus.SUCCEEDED,
            result={"exit_code": 1, "stderr": f"AssertionError: other-{n}"},
        )
        assert guard.observe(test, check) == "continue"


@pytest.mark.asyncio
@pytest.mark.e2e
async def test_repeated_read_pairs_prompt_once_then_stop_at_six_complete_cycles(
    tmp_path: Path,
) -> None:
    for file in ("a", "b"):
        (tmp_path / file).write_text(file)
    model = ScriptedModel(
        [
            ModelResponse(tool_calls=(ToolCall(str(i), "read_file", {"path": path}),))
            for i, path in enumerate("ab" * 7)
        ]
    )
    runtime = build_local_runtime(
        workspace=tmp_path, model=model, options=RuntimeOptions(local_first_enabled=True)
    )
    events: list[Event] = []

    async def collect(event: Event) -> None:
        events.append(event)

    runtime.events.subscribe("*", collect)
    result = await runtime.agent.run("compare")
    assert result.status is RunStatus.FAILED
    assert result.tool_calls == 12
    assert (result.failure_reason or "").startswith("loop_stuck:")
    assert [
        (e.name, e.step_id, e.data["count"], e.data["pattern"])
        for e in events
        if e.name.startswith("loop_guard_")
    ] == [("loop_guard_triggered", 6, 3, "read_pair"), ("loop_guard_stopped", 12, 6, "read_pair")]
    assert len([m for m in result.history if m.name == "recovery_hint"]) == 1


def test_read_pair_never_combines_changed_outputs_writes_or_truncated_previews() -> None:
    for tool in ("read_file", "write_file", "shell"):
        guard = RepetitionGuard()
        for i, path in enumerate("ab" * 7):
            call = ToolCall(str(i), tool, {"path": path})
            result = ToolObservation(
                str(i),
                tool,
                ToolStatus.SUCCEEDED,
                result={"content": str(i) if tool == "read_file" else "same"},
            )
            assert guard.observe(call, result) == "continue"
    guard = RepetitionGuard()
    for i, path in enumerate("ab" * 7):
        call = ToolCall(str(i), "read_file", {"path": path})
        assert (
            guard.observe(
                call,
                ToolObservation(
                    str(i), "read_file", ToolStatus.SUCCEEDED, result={"truncated": True}
                ),
            )
            == "continue"
        )


@pytest.mark.parametrize("mode", ["targets", "intervening_edit", "redacted", "truncated"])
def test_post_run_attribution_requires_equivalent_consecutive_actions(mode: str) -> None:
    records: list[TraceRecord] = []
    for i in range(1, 4):
        target = str(i) if mode == "targets" else ("[REDACTED]" if mode == "redacted" else "shared")
        records.extend(
            (
                TraceRecord(
                    "tool_call_started", "r", i, {"call_id": "c", "arguments": {"path": target}}
                ),
                TraceRecord(
                    "tool_call_completed",
                    "r",
                    i,
                    {
                        "call_id": "c",
                        "tool": "read_file",
                        "status": "succeeded",
                        "result": "same",
                        "truncated": mode == "truncated",
                    },
                ),
            )
        )
        if mode == "intervening_edit":
            records.append(
                TraceRecord(
                    "tool_call_completed",
                    "r",
                    i,
                    {"tool": "patch_file", "status": "succeeded", "result": i},
                )
            )
    trace = TraceRun.from_records(tuple(records))
    diagnosis = classify_failure(status="finished", verified=False, trace=trace)
    assert diagnosis.category is not FailureCategory.LOOP_STUCK


@pytest.mark.asyncio
@pytest.mark.e2e
@pytest.mark.parametrize("ids", [("same", "same"), ("ok", "")])
async def test_ambiguous_tool_ids_are_rejected_before_any_write(
    tmp_path: Path, ids: tuple[str, str]
) -> None:
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=tuple(
                    ToolCall(identity, "write_file", {"path": str(i), "content": "x"})
                    for i, identity in enumerate(ids)
                )
            ),
            ModelResponse("recovered"),
        ]
    )
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=model,
        options=RuntimeOptions(allow_write=True, context_strategy="budget"),
    )
    result = await runtime.agent.run("test invalid batch")
    assert result.tool_calls == 0
    assert result.answer == "recovered"
    assert any(
        m.name == "model_feedback" and "invalid_tool_call_ids" in m.content for m in result.history
    )
    assert all(not m.tool_calls for m in model.requests[-1].messages)
    assert not (tmp_path / "0").exists()
    assert not (tmp_path / "1").exists()


def test_stale_repeat_evidence_does_not_blame_a_later_independent_failure() -> None:
    repeated = tuple(
        TraceRecord(
            "tool_call_completed",
            "r",
            i,
            {"tool": "search", "status": "succeeded", "result": "none"},
        )
        for i in (1, 2, 3)
    )
    edit = TraceRecord(
        "tool_call_completed",
        "r",
        4,
        {"tool": "patch_file", "status": "succeeded", "result": {"path": "a"}},
    )
    trace = TraceRun.from_records((*repeated, edit))
    assert (
        classify_failure(status="finished", verified=False, trace=trace).category
        is not FailureCategory.LOOP_STUCK
    )


@pytest.mark.parametrize("content", ["[REDACTED]", "unseen trailing content"])
def test_partial_read_data_is_insufficient_for_an_exact_repetition(content: str) -> None:
    guard = RepetitionGuard()
    for i in range(6):
        call = ToolCall(str(i), "read_file", {"path": "a"})
        observation = ToolObservation(
            str(i),
            "read_file",
            ToolStatus.SUCCEEDED,
            result={"content": content},
            truncated=content != "[REDACTED]",
        )
        assert guard.observe(call, observation) == "continue"
