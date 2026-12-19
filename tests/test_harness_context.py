"""What the model actually keeps when turns, repairs and budgets interact."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from myagentrun.adapters import ScriptedModel
from myagentrun.application.context_assembly import ContextAssembly
from myagentrun.composition import RuntimeOptions, build_local_runtime
from myagentrun.context import (
    BudgetContext,
    RepositoryRetriever,
    RetrievalContext,
    SlidingWindowContext,
    SummaryCompactionContext,
)
from myagentrun.domain import Message, ModelResponse, Role, RunStatus, ToolCall, estimate_tokens


@pytest.mark.parametrize(
    "strategy",
    [BudgetContext(70), SlidingWindowContext(1), SummaryCompactionContext(1)],
)
def test_finish_feedback_never_replaces_the_current_followup(
    strategy: BudgetContext | SlidingWindowContext | SummaryCompactionContext,
) -> None:
    history = (
        Message(Role.SYSTEM, "work in package"),
        Message(Role.USER, "explain this repository"),
        Message(Role.USER, "repair the midnight boundary"),
        Message(Role.ASSISTANT, "candidate" * 22),
        Message(Role.USER, "repair 1: the value is wrong", name="extension_feedback"),
    )
    view = strategy.build(history, history[2].content)
    assert history[2] in view.messages
    assert history[-1] in view.messages
    assert history[2].content == "repair the midnight boundary"


def test_model_summary_includes_current_task_when_the_latest_input_was_feedback() -> None:
    strategy = SummaryCompactionContext(recent_messages=1, model_summary=True)
    state = strategy.new_handoff()
    assert state is not None
    history = (
        Message(Role.SYSTEM, "rules"),
        Message(Role.USER, "first task"),
        Message(Role.USER, "repair midnight"),
        Message(Role.ASSISTANT, "x" * 9_000),
        Message(Role.USER, "repair attempt", name="extension_feedback"),
    )
    plan = state.plan(
        strategy.build(history, "repair midnight"),
        history,
        1,
        4096,
        lambda request: estimate_tokens(request.messages),
    )
    assert plan is not None
    assert "repair midnight" in plan.request.messages[-1].content
    assert 2 in plan.indices
    assert 4 not in plan.indices


def _large_round() -> tuple[Message, ...]:
    calls = (ToolCall("a", "test", {}), ToolCall("b", "read_file", {"path": "b"}))
    payload = {
        "status": "succeeded",
        "result": {
            "exit_code": 1,
            "timed_out": False,
            "stdout": "noise" * 1250,
            "stderr": "AssertionError: midnight",
        },
    }
    return (
        Message(Role.SYSTEM, "rules"),
        Message(Role.USER, "task"),
        Message(Role.ASSISTANT, "", tool_calls=calls),
        Message(Role.TOOL, json.dumps(payload), name="test", tool_call_id="a"),
        Message(Role.TOOL, "small", name="read_file", tool_call_id="b"),
    )


def test_budget_shortens_long_output_before_dropping_the_latest_round() -> None:
    history = _large_round()
    for strategy in (
        BudgetContext(100),
        BudgetContext(400, lambda ms: 20 + sum(len(m.content) for m in ms)),
    ):
        view = strategy.build(history, "task")
        assert view.messages[:3] == history[:3]
        assert view.messages[-1] == history[-1]
        short = view.messages[3]
        assert (short.role, short.tool_call_id) == (Role.TOOL, "a")
        payload = json.loads(short.content)
        assert payload["context_pruned"]
        assert payload["exit_code"] == 1
        assert "AssertionError: midnight" in payload["diagnostics"]
        assert (
            view.estimated_tokens == strategy.count_tokens(view.messages) <= strategy.input_budget
        )
        assert view.metadata["pruned_tool_result_indices"] == [3]
        assert view.omitted_messages == 0
    assert history == _large_round()
    assert BudgetContext(5).build(history, "task").messages == history[:2]


def test_budget_round_rejects_unmatched_replies() -> None:
    history = _large_round()
    for malformed in (history[:-1], (*history, history[-1]), (*history[:2], history[-1])):
        with pytest.raises(ValueError, match="tool round"):
            BudgetContext(100).build(malformed, "task")


def test_budget_default_counts_whole_input_and_keeps_custom_counters_authoritative() -> None:
    history = (
        Message(Role.SYSTEM, "x"),
        Message(Role.USER, "t"),
        *(Message(Role.ASSISTANT, "a" * size) for size in range(1, 20)),
    )

    def reference(messages: tuple[Message, ...]) -> int:
        return estimate_tokens(messages)

    for size in range(1, 55):
        view = BudgetContext(size).build(history, "t")
        assert view == BudgetContext(size, reference).build(history, "t")
    nonlinear = BudgetContext(25, lambda messages: len(messages) ** 2).build(history, "t")
    assert nonlinear.messages == (*history[:2], *history[-3:])


@pytest.mark.parametrize(
    "strategy", [SlidingWindowContext(1), SummaryCompactionContext(1), BudgetContext(2)]
)
def test_sources_point_to_the_occurrence_retained_by_the_strategy(
    strategy: BudgetContext | SlidingWindowContext | SummaryCompactionContext,
) -> None:
    message = Message(Role.ASSISTANT, "repeat")
    history = (
        Message(Role.SYSTEM, "x"),
        Message(Role.USER, "t"),
        message,
        Message(Role.ASSISTANT, "ignored" * 20),
        message,
    )
    view = ContextAssembly(strategy).build(history, "t")
    sources = view.metadata["sources"]
    assert isinstance(sources, list)
    records = {item["source_id"]: item for item in sources if isinstance(item, dict)}
    assert records["history:4"]["order"] is not None
    assert records["history:2"]["order"] is None
    assert records["history:2"]["omission_reason"] != "none"


def test_window_records_no_extension_when_nothing_was_trimmed() -> None:
    history = (Message(Role.SYSTEM, "rules"), Message(Role.USER, "task"))
    assert (
        SlidingWindowContext(20).build(history, "task").metadata["window_extended_for_tool_round"]
        == 0
    )


@pytest.mark.asyncio
@pytest.mark.e2e
@pytest.mark.parametrize("strategy", ["budget", "sliding", "summary", "summary_pruned"])
async def test_no_plan_context_retains_observed_files_and_unresolved_edits_only_in_the_view(
    tmp_path: Path,
    strategy: str,
) -> None:
    (tmp_path / "b").write_text("original")
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall("ok", "write_file", {"path": "a", "content": "x" * 4000}),
                    ToolCall(
                        "miss",
                        "patch_file",
                        {"path": "b", "expected": "absent", "replacement": "correct"},
                    ),
                )
            ),
            ModelResponse(tool_calls=(ToolCall("inspection", "read_file", {"path": "b"}),)),
            ModelResponse("report blockers"),
        ]
    )
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=model,
        options=RuntimeOptions(
            context_strategy=strategy,
            # Force budget omission by size, window omission by the next turn.
            context_input_budget=200 if strategy == "budget" else 8192,
            sliding_window=1,
            recent_messages=1,
            allow_write=True,
        ),
    )
    result = await runtime.agent.run("fix both")
    assert result.status is RunStatus.FINISHED, result.failure_reason
    messages = model.requests[-1].messages
    progress = [m for m in messages if m.name == "workspace_progress"]
    assert len(progress) == 1
    assert progress[0].role is Role.USER
    assert not progress[0].is_task
    assert json.loads(progress[0].content) == {
        "modified_files": ["a"],
        "unresolved_edits": {"b": "patch_mismatch"},
        "failed_checks": [],
    }
    assert all(m.name != "workspace_progress" for m in result.history)
    assert (tmp_path / "a").read_text() == "x" * 4000
    if strategy == "budget":
        assert estimate_tokens(messages) <= 200


def test_trimmed_check_is_resolved_by_the_same_command_only() -> None:
    history: tuple[Message, ...] = (Message(Role.SYSTEM, "rules"), Message(Role.USER, "task"))
    for i, (target, code) in enumerate((("a", 1), ("b", 0), ("a", 0))):
        call = ToolCall(str(i), "shell", {"argv": ["pytest", target]})
        history = (
            *history,
            Message(Role.ASSISTANT, "", tool_calls=(call,)),
            Message(
                Role.TOOL,
                json.dumps({"status": "succeeded", "result": {"exit_code": code}}),
                tool_call_id=str(i),
                name="shell",
            ),
        )
        view = SlidingWindowContext(1).build(
            (*history, Message(Role.ASSISTANT, "thinking")), "task"
        )
        progress = [m for m in view.messages if m.name == "workspace_progress"]
        if target == "a" and code == 0:
            assert not progress
        else:
            assert len(progress) == 1
            assert json.loads(progress[0].content)["failed_checks"] == ["shell: exit_code=1"]
            assert view.metadata["workspace_progress_source_indices"] == [3]


def test_summary_and_repository_data_do_not_gain_system_authority_without_skills(
    tmp_path: Path,
) -> None:
    history = (
        Message(Role.SYSTEM, "rules"),
        Message(Role.USER, "task"),
        Message(Role.ASSISTANT, "old"),
        Message(Role.ASSISTANT, "new"),
    )
    (tmp_path / "note.py").write_text("# task evidence")
    base = SummaryCompactionContext(1)
    view = ContextAssembly(RetrievalContext(base, RepositoryRetriever(tmp_path))).build(
        history, "task"
    )
    derived = [m for m in view.messages if m.name in {"context_summary", "repo_retrieval"}]
    assert len(derived) == 2
    assert all(m.role is Role.USER and not m.is_task for m in derived)


def test_preview_threshold_does_not_hide_a_repairable_failure_under_a_small_budget() -> None:
    history = list(_large_round())
    history[3] = replace(
        history[3], content=history[3].content.replace("noise" * 1250, "noise" * 100)
    )
    assert len(history[3].content) < 1200
    view = BudgetContext(100).build(tuple(history), "task")
    assert "AssertionError: midnight" in str(view.messages)
    assert view.estimated_tokens <= 100
    assert view.metadata["pruned_tool_result_indices"] == [3]


@pytest.mark.asyncio
@pytest.mark.e2e
async def test_new_plan_on_followup_does_not_erase_files_from_the_previous_turn(
    tmp_path: Path,
) -> None:
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall("saved", "write_file", {"path": "previous.py", "content": "data"}),
                )
            ),
            ModelResponse("saved"),
            ModelResponse("summarized"),
        ]
    )
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=model,
        options=RuntimeOptions(
            context_strategy="sliding", sliding_window=1, local_first_enabled=True, allow_write=True
        ),
    )
    previous = await runtime.agent.run("create a file")
    assert previous.answer == "saved"
    assert not any(m.name == "workspace_progress" for m in model.requests[1].messages)
    followup = await runtime.agent.run("which files changed?", prior_history=previous.history)
    assert followup.answer == "summarized"
    assert "previous.py" in str(model.requests[-1].messages)
    assert not any(m.name == "workspace_progress" for m in followup.history)


def test_custom_counter_sees_chronological_whole_candidates_across_interleaved_pins() -> None:
    history = (
        Message(Role.SYSTEM, "root"),
        Message(Role.USER, "old"),
        Message(Role.ASSISTANT, "old reply"),
        Message(Role.SYSTEM, "retain", name="critical_decision"),
        Message(Role.USER, "now"),
        Message(Role.ASSISTANT, "action", tool_calls=(ToolCall("r", "read_file", {"path": "q"}),)),
        Message(Role.TOOL, "reply", tool_call_id="r", name="read_file"),
        Message(Role.SYSTEM, "current plan", name="plan_state"),
        Message(Role.ASSISTANT, "last"),
    )

    def ordered(messages: tuple[Message, ...]) -> int:
        positions = [history.index(m) for m in messages]
        assert positions == sorted(set(positions))
        assert (5 in positions) == (6 in positions)
        return len(positions)

    view = BudgetContext(8, ordered).build(history, "now")
    assert view.messages == history[:2] + history[3:]
