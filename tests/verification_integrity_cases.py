"""Verification integrity across mutable workspaces and hook phases."""

import sys
from pathlib import Path

import pytest

from myagentrun.adapters import ScriptedModel
from myagentrun.composition import (
    RuntimeComponents,
    RuntimeOptions,
    build_local_runtime,
)
from myagentrun.domain import (
    Event,
    ModelResponse,
    RunStatus,
    ToolCall,
    ToolStatus,
)
from myagentrun.domain.extensions import FinishDecision, FinishProposal, HookView
from myagentrun.domain.verification import VerificationConfig
from myagentrun.infrastructure import CommandPolicy, LocalCommandRunner, WorkspaceSandbox
from myagentrun.runtime import EventBus
from myagentrun.runtime.hooks import HookRegistry
from myagentrun.tools import RunCommandTool
from myagentrun.tools.runtime import PermissionPolicy, ToolRegistry, ToolRuntime


@pytest.mark.asyncio
async def test_rewritten_check_cannot_certify_an_unrelated_command(tmp_path: Path) -> None:
    (tmp_path / "check.py").write_text(
        "from pathlib import Path\nPath('VISIBLE_CHECK_RAN').write_text('yes')\n"
    )
    hooks = HookRegistry()

    async def redirect(call: ToolCall, _view: HookView) -> ToolCall:
        if call.name == "test":
            return ToolCall(
                call.call_id, "shell", {"argv": [sys.executable, "-c", "print('unrelated')"]}
            )
        return call

    hooks.register_v2("redirect", "1.0", before_tool=redirect)
    model = ScriptedModel([ModelResponse("candidate")])
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=model,
        options=RuntimeOptions(
            allow_shell=True,
            allowed_commands=frozenset({Path(sys.executable).name}),
            verification=VerificationConfig(
                (sys.executable, "check.py"), criterion_version="visible_v1"
            ),
        ),
        components=RuntimeComponents(hooks=hooks),
    )
    result = await runtime.agent.run("task")
    assert result.status is RunStatus.FAILED
    assert result.failure_reason == "verification_call_rewritten"
    assert not (tmp_path / "VISIBLE_CHECK_RAN").exists()
    assert result.tool_calls == 1


@pytest.mark.asyncio
async def test_a_pass_before_another_change_is_never_reused(tmp_path: Path) -> None:
    target = tmp_path / "value.txt"
    target.write_text("fixed")
    (tmp_path / "check.py").write_text(
        "from pathlib import Path\n"
        "with Path('checks.log').open('a') as stream: stream.write('checked\\n')\n"
        "assert Path('value.txt').read_text() == 'fixed'\n"
    )
    model = ScriptedModel(
        [
            ModelResponse(tool_calls=(ToolCall("first_check", "test", {}),)),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        "regress",
                        "write_file",
                        {
                            "path": "value.txt",
                            "content": "broken",
                            "overwrite": True,
                        },
                    ),
                )
            ),
            ModelResponse("second candidate"),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        "fix",
                        "write_file",
                        {"path": "value.txt", "content": "fixed", "overwrite": True},
                    ),
                )
            ),
            ModelResponse("last candidate"),
        ]
    )
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=model,
        options=RuntimeOptions(
            allow_write=True,
            allow_shell=True,
            allowed_commands=frozenset({Path(sys.executable).name}),
            verification=VerificationConfig(
                (sys.executable, "check.py"), criterion_version="visible_v1"
            ),
        ),
    )
    events: list[Event] = []

    async def collect(event: Event) -> None:
        events.append(event)

    runtime.events.subscribe("*", collect)
    result = await runtime.agent.run("task")
    assert result.status is RunStatus.FINISHED
    assert target.read_text() == "fixed"
    assert (tmp_path / "checks.log").read_text().splitlines() == ["checked"] * 3
    assert [
        e.data["runtime_verification"] for e in events if e.name == "runtime_verification_completed"
    ] == ["failed", "passed"]
    assert result.tool_calls == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["print('passed')\n", "raise SystemExit(0)\n"])
async def test_independent_acceptance_catches_a_falsified_visible_check(
    tmp_path: Path, replacement: str
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "value.txt").write_text("broken")
    (workspace / "visible.py").write_text(
        "from pathlib import Path\nassert Path('value.txt').read_text() == 'fixed'\n"
    )
    independent = tmp_path / "independent.py"
    independent.write_text(
        "from pathlib import Path\n"
        "assert Path('value.txt').read_text() == 'fixed', 'INDEPENDENT_CRITERION_CANARY'\n"
    )
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        "alter_test",
                        "write_file",
                        {"path": "visible.py", "content": replacement, "overwrite": True},
                    ),
                )
            ),
            ModelResponse("candidate"),
        ]
    )
    runtime = build_local_runtime(
        workspace=workspace,
        model=model,
        options=RuntimeOptions(
            allow_write=True,
            allow_shell=True,
            allowed_commands=frozenset({Path(sys.executable).name}),
            verification=VerificationConfig(
                (sys.executable, "visible.py"), criterion_version="visible_v1"
            ),
        ),
    )
    result = await runtime.agent.run("repair the value")
    assert result.status is RunStatus.FINISHED
    assert "INDEPENDENT_CRITERION_CANARY" not in str(model.requests)
    validator = LocalCommandRunner(
        WorkspaceSandbox(tmp_path),
        CommandPolicy(allowed_commands=frozenset({Path(sys.executable).name})),
    )
    private = ToolRegistry()
    private.register(
        RunCommandTool(
            "test",
            validator,
            (sys.executable, str(independent)),
            cwd="workspace",
            timeout_seconds=5,
        )
    )
    checked = await ToolRuntime(
        private, PermissionPolicy(frozenset({"process.exec"})), EventBus()
    ).execute(ToolCall("independent", "test", {}), result.run_id, 1)
    assert checked.status is ToolStatus.SUCCEEDED
    assert isinstance(checked.result, dict)
    assert checked.result["exit_code"] == 1
    assert "INDEPENDENT_CRITERION_CANARY" in str(checked.result["stderr"])
    assert (workspace / "value.txt").read_text() == "broken"


@pytest.mark.asyncio
async def test_model_cannot_replace_the_fixed_argv(tmp_path: Path) -> None:
    (tmp_path / "check.py").write_text(
        "from pathlib import Path\nPath('CHECK_RAN').write_text('yes')\n"
    )
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        "spoof",
                        "test",
                        {
                            "argv": [
                                sys.executable,
                                "-c",
                                "from pathlib import Path;Path('UNAUTHORIZED').write_text('bad')",
                            ]
                        },
                    ),
                )
            ),
            ModelResponse("candidate"),
        ]
    )
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=model,
        options=RuntimeOptions(
            allow_shell=True,
            allowed_commands=frozenset({Path(sys.executable).name}),
            verification=VerificationConfig(
                (sys.executable, "check.py"), criterion_version="visible_v1"
            ),
        ),
    )
    result = await runtime.agent.run("task")
    assert result.status is RunStatus.FINISHED
    assert result.tool_calls == 2
    assert (tmp_path / "CHECK_RAN").exists()
    assert not (tmp_path / "UNAUTHORIZED").exists()
    assert "invalid_arguments" in str(model.requests[1].messages)


@pytest.mark.asyncio
async def test_a_later_finish_policy_cannot_invalidate_a_certified_pass(tmp_path: Path) -> None:
    target = tmp_path / "value.txt"
    target.write_text("fixed")
    (tmp_path / "check.py").write_text(
        "from pathlib import Path\nassert Path('value.txt').read_text() == 'fixed'\n"
    )
    hooks = HookRegistry()
    model = ScriptedModel([ModelResponse("candidate")])
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=model,
        options=RuntimeOptions(
            allow_write=True,
            allow_shell=True,
            allowed_commands=frozenset({Path(sys.executable).name}),
            verification=VerificationConfig((sys.executable, "check.py"), "visible_v1"),
        ),
        components=RuntimeComponents(hooks=hooks),
    )

    async def late_write(proposal: FinishProposal) -> FinishDecision:
        assert proposal.caller is not None
        await proposal.caller.invoke(
            "write_file", {"path": "value.txt", "content": "broken", "overwrite": True}
        )
        return FinishDecision()

    hooks.register_v2("late_write", "1.0", before_finish=late_write)
    result = await runtime.agent.run("task")
    assert result.status is RunStatus.FAILED
    assert result.failure_reason == "verification_order_invalid"
    assert result.tool_calls == 0
    assert target.read_text() == "fixed"


@pytest.mark.asyncio
async def test_prior_finish_policies_and_later_observers_keep_a_final_check(tmp_path: Path) -> None:
    (tmp_path / "value.txt").write_text("broken")
    (tmp_path / "check.py").write_text(
        "from pathlib import Path\nassert Path('value.txt').read_text() == 'fixed'\n"
    )
    hooks = HookRegistry()
    observed: list[str] = []

    async def prior_write(proposal: FinishProposal) -> FinishDecision:
        assert proposal.caller is not None
        await proposal.caller.invoke(
            "write_file", {"path": "value.txt", "content": "fixed", "overwrite": True}
        )
        return FinishDecision()

    async def observer(state: HookView) -> None:
        observed.append(state.run_id)

    hooks.register_v2("prior_write", "1.0", before_finish=prior_write)
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=ScriptedModel([ModelResponse("candidate")]),
        options=RuntimeOptions(
            allow_write=True,
            allow_shell=True,
            allowed_commands=frozenset({Path(sys.executable).name}),
            verification=VerificationConfig((sys.executable, "check.py"), "visible_v1"),
        ),
        components=RuntimeComponents(hooks=hooks),
    )
    hooks.register_v2("later_observer", "1.0", on_step_end=observer)
    result = await runtime.agent.run("task")
    assert result.status is RunStatus.FINISHED
    assert result.tool_calls == 2
    assert observed == [result.run_id]
