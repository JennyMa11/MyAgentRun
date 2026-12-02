"""End-to-end terminal workflows with offline models and temporary repositories."""

import asyncio
import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from interactive_cli_support import stub_input, stub_model
from myagentrun.adapters import ScriptedModel
from myagentrun.adapters.conversations import JsonConversationRepository
from myagentrun.cli import main
from myagentrun.composition import RuntimeOptions, build_local_runtime
from myagentrun.domain import ModelRequest, ModelResponse, ToolCall
from myagentrun.domain.harness import StreamEvent
from myagentrun.terminal import TerminalInput, create_prompt_session


@pytest.mark.e2e
def test_manual_test_feedback_reaches_an_existing_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = stub_model(monkeypatch, [ModelResponse("First answer"), ModelResponse("Second")])
    stub_input(monkeypatch, ["first task", "/test", "check the test result", "/exit"])
    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "work",
                "--workspace",
                str(tmp_path),
                "--script",
                "offline.json",
                "--test-command",
                f"{sys.executable} -c 'print(8675309)'",
                "--allow-command",
                Path(sys.executable).name,
            ]
        )
    assert exit_info.value.code == 0
    assert len(model.requests) == 2
    assert any(
        msg.name == "verification_status" and "8675309" in msg.content
        for msg in model.requests[1].messages
    )
    repository = JsonConversationRepository(tmp_path)
    (session,) = asyncio.run(repository.list())
    history = asyncio.run(repository.history(session.session_id))
    assert sum(msg.name == "verification_status" for msg in history) == 1


@pytest.mark.e2e
def test_work_forks_a_saved_turn_without_model_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def seed() -> tuple[str, str]:
        runtime = build_local_runtime(
            workspace=tmp_path,
            model=ScriptedModel([ModelResponse("before fork"), ModelResponse("after fork")]),
            options=RuntimeOptions(),
        )
        assert runtime.conversations is not None
        try:
            first = await runtime.conversations.run_turn("first", run_id="first_run")
            await runtime.conversations.run_turn("second", session_id=first.session_id)
            return first.run_id, first.session_id
        finally:
            assert runtime.close is not None
            await runtime.close()

    run_id, parent_id = asyncio.run(seed())
    for key in ("DEEPSEEK_API_KEY", "MYAGENTRUN_MODEL_PROFILE", "MYAGENTRUN_MODEL_ENDPOINT"):
        monkeypatch.delenv(key, raising=False)
    stub_input(monkeypatch, [f"/fork {run_id}", "/exit"])
    with pytest.raises(SystemExit) as exit_info:
        main(["work", "--workspace", str(tmp_path), "--model-profile", "deepseek"])
    assert exit_info.value.code == 0
    assert "Forked into" in capsys.readouterr().out
    repository = JsonConversationRepository(tmp_path)
    branch = next(
        item for item in asyncio.run(repository.list()) if item.parent_session_id == parent_id
    )
    contents = [msg.content for msg in asyncio.run(repository.history(branch.session_id))]
    assert "before fork" in contents
    assert "after fork" not in contents


@pytest.mark.e2e
def test_work_renders_followup_after_a_streamed_tool_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class MixedModel(ScriptedModel):
        async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
            response = await self.complete(request)
            if response.tool_calls:
                yield StreamEvent(text=response.content)
            yield StreamEvent(response=response)

    model = MixedModel(
        [
            ModelResponse(
                "Inspecting.",
                tool_calls=(ToolCall("inspect", "read_file", {"path": "example.txt"}),),
            ),
            ModelResponse("Final answer."),
        ]
    )
    (tmp_path / "example.txt").write_text("fixture")
    monkeypatch.setattr(ScriptedModel, "from_file", lambda _: model)
    stub_input(monkeypatch, ["inspect", "/exit"])
    with pytest.raises(SystemExit) as exit_info:
        main(["work", "--workspace", str(tmp_path), "--script", "offline.json", "--stream"])
    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    assert "assistant > Inspecting.\n  → read_file" in output
    assert "Step 2 · waiting for model" in output
    assert output.count("assistant > Final answer.") == 1


@pytest.mark.e2e
@pytest.mark.parametrize(("key", "expected"), [("y", "after"), ("n", "before")])
def test_work_approval_controls_the_actual_file_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: str,
    expected: str,
) -> None:
    target = tmp_path / "fixture.txt"
    target.write_text("before")
    stub_model(
        monkeypatch,
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        "patch",
                        "patch_file",
                        {"path": target.name, "expected": "before", "replacement": "after"},
                    ),
                )
            ),
            ModelResponse("settled"),
        ],
    )
    with create_pipe_input() as pipe:
        session = create_prompt_session(input_stream=pipe, output=DummyOutput())
        monkeypatch.setattr(
            "myagentrun.interactive.TerminalInput", lambda **_kwargs: TerminalInput(session)
        )
        pipe.send_text(f"edit the file\r{key}\r/exit\r")
        with pytest.raises(SystemExit) as exit_info:
            main(
                [
                    "work",
                    "--workspace",
                    str(tmp_path),
                    "--script",
                    "offline.json",
                    "--approval-mode",
                    "ask",
                ]
            )
    assert exit_info.value.code == 0
    assert target.read_text() == expected
    assert "Approval required" in capsys.readouterr().out


@pytest.mark.e2e
@pytest.mark.skipif(sys.platform == "win32", reason="uses POSIX signal and process groups")
def test_work_interrupt_cleans_up_manual_test_children_and_returns_to_prompt(
    tmp_path: Path,
) -> None:
    script = tmp_path / "check.py"
    script.write_text(
        "import os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "Path('ready').write_text(str(child.pid))\n"
        "time.sleep(30)\n"
    )
    responses = tmp_path / "responses.json"
    responses.write_text("[]")
    env = {key: value for key, value in os.environ.items() if not key.startswith("MYAGENTRUN_")}
    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "myagentrun",
            "work",
            "--workspace",
            str(tmp_path),
            "--script",
            str(responses),
            "--allow-command",
            Path(sys.executable).name,
            "--test-command",
            shlex.join((sys.executable, str(script))),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    ) as process:
        try:
            assert process.stdin is not None
            process.stdin.write("/test\n")
            process.stdin.flush()
            ready = tmp_path / "ready"
            deadline = time.monotonic() + 5
            while not ready.is_file() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ready.is_file()
            child_pid = int(ready.read_text())
            process.send_signal(signal.SIGINT)
            stdout, stderr = process.communicate("/exit\n", timeout=5)
            assert process.returncode == 0, stderr
            assert "Test cancelled; command cleanup completed." in stdout
            assert "Goodbye." in stdout
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)


@pytest.mark.e2e
def test_work_diff_requires_no_model_and_redacts_configured_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "sk-private-diff-synthetic-0123456789"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, timeout=5)
    (tmp_path / "note.txt").write_text("before\n")
    subprocess.run(["git", "add", "note.txt"], cwd=tmp_path, check=True, timeout=5)
    (tmp_path / "note.txt").write_text(f"after\nAPI_KEY={secret}\n")
    stub_input(monkeypatch, ["/diff", "/exit"])
    with pytest.raises(SystemExit) as exit_info:
        main(["work", "--workspace", str(tmp_path), "--model-profile", "deepseek"])
    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    assert "+after" in output
    assert secret not in output
    traces = list((tmp_path / ".myagentrun" / "traces").glob("*.jsonl"))
    assert traces
    assert all(secret not in trace.read_text() for trace in traces)
