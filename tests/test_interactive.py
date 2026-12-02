"""Interactive CLI contracts, using offline model responses and temporary workspaces."""

from __future__ import annotations

import asyncio
import getpass
import json
import os
import re
import warnings
from collections.abc import Mapping
from pathlib import Path

import pytest

from interactive_cli_support import run_scripted_chat, stub_input, stub_model
from myagentrun.adapters import ModelProfile, ScriptedModel
from myagentrun.cli import main
from myagentrun.composition import LocalRuntime, RuntimeOptions, build_local_runtime
from myagentrun.domain import AgentBudget, ModelRequest, ModelResponse, Role, ToolCall
from myagentrun.interactive import InteractiveChat


def test_no_arguments_opens_chat_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    stub_input(monkeypatch, ["/help", "/status", "/exit"])
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert "Model: deepseek" in output
    assert "/clear" in output
    assert "Permissions: write" in output


def test_chat_keeps_follow_ups_and_clear_starts_fresh(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = stub_model(monkeypatch, [ModelResponse(content=s) for s in ("first", "second", "new")])
    stub_input(monkeypatch, ["one", "two", "/clear", "three", "/exit"])
    run_scripted_chat(tmp_path)
    assert [m.content for m in model.requests[1].messages[1:]] == ["one", "first", "two"]
    assert [m.content for m in model.requests[2].messages[1:]] == ["three"]
    traces = list((tmp_path / ".myagentrun/traces").glob("*.jsonl"))
    assert len(traces) == 3
    assert len(list((tmp_path / ".myagentrun/sessions").glob("*.json"))) == 3
    assert "second" in capsys.readouterr().out


def test_chat_displays_progress_and_does_not_grant_write(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = tmp_path / "code.py"
    target.write_text("original")
    stub_model(
        monkeypatch,
        [
            ModelResponse(
                tool_calls=(ToolCall("a", "write_file", {"path": "code.py", "content": "changed"}),)
            ),
            ModelResponse(content="could not write"),
        ],
    )
    stub_input(monkeypatch, ["edit", "/exit"])
    run_scripted_chat(tmp_path)
    assert target.read_text() == "original"
    output = capsys.readouterr().out
    assert "write_file" in output
    assert "invalid" in output
    assert "Thinking" not in output
    events = [
        json.loads(line)
        for path in (tmp_path / ".myagentrun/traces").glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert any(event["name"] == "model_call_started" for event in events)


def test_tool_progress_reports_the_observed_duration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "code.py").write_text("value = 1")
    stub_model(
        monkeypatch,
        [
            ModelResponse(tool_calls=(ToolCall("read", "read_file", {"path": "code.py"}),)),
            ModelResponse(content="read it"),
        ],
    )
    stub_input(monkeypatch, ["inspect", "/exit"])
    run_scripted_chat(tmp_path)
    assert re.search(r"← read_file: succeeded · \d+ms", capsys.readouterr().out)


def test_status_bar_line_reports_permissions_and_last_turn(tmp_path: Path) -> None:
    options = RuntimeOptions(allow_write=True, allow_shell=True)
    chat = InteractiveChat(
        workspace=tmp_path,
        runtime_factory=lambda: build_local_runtime(
            workspace=tmp_path, model=ScriptedModel([]), options=options
        ),
        model_label="deepseek",
        options=options,
        cost_reportable=False,
    )
    line = chat._status_line()
    assert "deepseek" in line
    assert tmp_path.name in line
    assert "write+shell" in line
    assert "no turns yet" in line


def test_budget_command_reports_and_updates_run_limits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    applied: list[AgentBudget] = []
    stub_input(
        monkeypatch,
        ["/budget", "/budget tokens 250000", "/budget seconds 1200", "/budget tokens 0", "/exit"],
    )
    chat = InteractiveChat(
        workspace=tmp_path,
        runtime_factory=lambda: build_local_runtime(
            workspace=tmp_path, model=ScriptedModel([]), options=RuntimeOptions()
        ),
        model_label="test",
        options=RuntimeOptions(),
        cost_reportable=False,
        budget=AgentBudget(),
        budget_applier=applied.append,
    )

    assert chat.run() == 0

    output = capsys.readouterr().out
    assert "50 steps · 100000 tokens · 100 tool calls · 900s" in output
    assert applied == [
        AgentBudget(max_tokens=250_000),
        AgentBudget(max_tokens=250_000, max_duration_seconds=1200),
    ]
    assert "Budget values must be positive." in output


def test_chat_resume_restores_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    stub_model(monkeypatch, [ModelResponse(content="remember this")])
    stub_input(monkeypatch, ["one", "/exit"])
    run_scripted_chat(tmp_path)
    run_id = next((tmp_path / ".myagentrun/sessions").glob("*.json")).stem
    model = stub_model(monkeypatch, [ModelResponse(content="remembered")])
    stub_input(monkeypatch, ["two", "/exit"])
    run_scripted_chat(tmp_path, "--resume", run_id)
    assert [m.content for m in model.requests[0].messages[1:]] == ["one", "remember this", "two"]


def test_cancelled_turn_returns_to_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class CancelOnce(ScriptedModel):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            if not self.requests:
                self.requests.append(request)
                raise asyncio.CancelledError
            return await super().complete(request)

    model = CancelOnce([ModelResponse(content="recovered")])
    monkeypatch.setattr(ScriptedModel, "from_file", lambda _path: model)
    stub_input(monkeypatch, ["cancel me", "continue", "/exit"])
    run_scripted_chat(tmp_path)
    records = [
        json.loads(p.read_text()) for p in (tmp_path / ".myagentrun/sessions").glob("*.json")
    ]
    assert {r["status"] for r in records} == {"cancelled", "finished"}
    assert any(
        m.role is Role.USER and m.content == "cancel me" for m in model.requests[-1].messages
    )


def test_missing_credentials_returns_to_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("MYAGENTRUN_API_KEY_ENV", raising=False)
    monkeypatch.delenv("MYAGENTRUN_MODEL_PROFILE", raising=False)
    monkeypatch.delenv("MYAGENTRUN_MODEL_ENDPOINT", raising=False)
    monkeypatch.setattr(getpass, "getpass", lambda _prompt: (_ for _ in ()).throw(EOFError()))
    stub_input(monkeypatch, ["hello", "/help", "/exit"])
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "DEEPSEEK_API_KEY" in out
    assert "/clear" in out
    assert not (tmp_path / ".myagentrun/traces").exists()


def test_multiline_and_invalid_resume_keep_the_conversation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = stub_model(
        monkeypatch, [ModelResponse(content="ok"), ModelResponse(content="still here")]
    )
    stub_input(monkeypatch, ["first\\", "second", "/resume ../../outside", "continue"])
    run_scripted_chat(tmp_path)
    assert model.requests[0].messages[-1].content == "first\nsecond"
    assert model.requests[1].messages[1].content == "first\nsecond"
    assert "Cannot resume" in capsys.readouterr().out


def test_turns_share_one_event_loop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    loops: list[asyncio.AbstractEventLoop] = []

    class LoopAwareModel(ScriptedModel):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            loops.append(asyncio.get_running_loop())
            return await super().complete(request)

    model = LoopAwareModel([ModelResponse(content="first"), ModelResponse(content="second")])
    monkeypatch.setattr(ScriptedModel, "from_file", lambda _path: model)
    stub_input(monkeypatch, ["one", "two", "/exit"])
    run_scripted_chat(tmp_path)
    assert len(loops) == 2
    assert loops[0] is loops[1]


def test_key_entry_stays_in_memory_and_never_appears_in_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "sk-private-terminal-key-1234567890"
    received: list[str] = []
    options = RuntimeOptions()
    model = ScriptedModel([ModelResponse(content="ok")])

    def factory() -> LocalRuntime:
        raise ValueError("Missing credential")

    def credentials(key: str) -> LocalRuntime:
        received.append(key)
        return build_local_runtime(workspace=tmp_path, model=model, options=options)

    monkeypatch.setattr(getpass, "getpass", lambda _prompt: secret)
    stub_input(monkeypatch, ["/key", "hello", "/exit"])
    chat = InteractiveChat(
        workspace=tmp_path,
        runtime_factory=factory,
        model_label="test",
        options=options,
        cost_reportable=False,
        credential_factory=credentials,
    )
    assert chat.run() == 0
    assert received == [secret]
    assert secret not in capsys.readouterr().out
    for path in (tmp_path / ".myagentrun").rglob("*"):
        if path.is_file():
            assert secret not in path.read_text()


@pytest.mark.integration
def test_manual_test_needs_no_provider_credential(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    stub_input(monkeypatch, ["/test", "/exit"])
    with pytest.raises(SystemExit) as exc:
        main(["work", "--workspace", str(tmp_path), "--test-command", "python -c 'print(321)'"])
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert "test: passed" in output
    assert "321" in output
    assert "Thinking" not in output


def test_key_entry_refuses_echo_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    received: list[str] = []

    def credentials(key: str) -> LocalRuntime:
        received.append(key)
        return build_local_runtime(
            workspace=tmp_path, model=ScriptedModel([]), options=RuntimeOptions()
        )

    def insecure_prompt(_prompt: str) -> str:
        warnings.warn("Cannot control echo on the terminal", getpass.GetPassWarning, stacklevel=2)
        return "private-key"

    monkeypatch.setattr(getpass, "getpass", insecure_prompt)
    stub_input(monkeypatch, ["/key", "/exit"])
    chat = InteractiveChat(
        workspace=tmp_path,
        runtime_factory=lambda: credentials("unused"),
        model_label="test",
        options=RuntimeOptions(),
        cost_reportable=False,
        credential_factory=credentials,
    )
    assert chat.run() == 0
    assert received == []
    assert "cannot hide input" in capsys.readouterr().out


def test_first_task_configures_and_saves_key_then_next_start_reuses_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    received: list[str] = []
    prompts: list[str] = []
    secret = "synthetic-saved-terminal-key"

    def provider(
        profile: ModelProfile, *, environ: Mapping[str, str], temperature: float, max_attempts: int
    ) -> ScriptedModel:
        del temperature, max_attempts
        received.append(profile.api_key(environ))
        return ScriptedModel([ModelResponse(content=f"completed {secret}")])

    def key_input(prompt: str) -> str:
        prompts.append(prompt)
        return secret

    monkeypatch.setattr("myagentrun.commands.models.build_provider_model", provider)
    monkeypatch.setattr(getpass, "getpass", key_input)
    for _ in range(2):
        stub_input(monkeypatch, ["hello", "/exit"])
        with pytest.raises(SystemExit) as exc:
            main(["work", "--workspace", str(tmp_path)])
        assert exc.value.code == 0
    assert received == [secret, secret]
    assert len(prompts) == 1
    credential_file = tmp_path / ".myagentrun" / "credentials.toml"
    assert secret in credential_file.read_text()
    output = capsys.readouterr().out
    assert "Key saved" in output
    assert "workspace config" in output
    assert secret not in output
    assert "DEEPSEEK_API_KEY" not in os.environ
    for path in (tmp_path / ".myagentrun").rglob("*"):
        if path.is_file() and path != credential_file:
            assert secret not in path.read_text()


@pytest.mark.parametrize("source", ["global config", "workspace config", "environment"])
def test_chat_uses_layered_credential_without_prompting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: str
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    global_file = tmp_path / "global" / "credentials.toml"
    global_file.parent.mkdir()
    global_file.write_text('[credentials]\nDEEPSEEK_API_KEY = "global-key"\n')
    expected = "global-key"
    if source != "global config":
        project_file = tmp_path / ".myagentrun" / "credentials.toml"
        project_file.parent.mkdir()
        project_file.write_text('[credentials]\nDEEPSEEK_API_KEY = "workspace-key"\n')
        expected = "workspace-key"
    if source == "environment":
        monkeypatch.setenv("DEEPSEEK_API_KEY", "environment-key")
        expected = "environment-key"
    received: list[str] = []

    def provider(
        profile: ModelProfile, *, environ: Mapping[str, str], temperature: float, max_attempts: int
    ) -> ScriptedModel:
        del temperature, max_attempts
        received.append(profile.api_key(environ))
        return ScriptedModel([ModelResponse(content="done")])

    def unexpected_prompt(_prompt: str) -> str:
        pytest.fail("An existing credential must not prompt again")

    monkeypatch.setattr("myagentrun.commands.models.build_provider_model", provider)
    monkeypatch.setattr(getpass, "getpass", unexpected_prompt)
    stub_input(monkeypatch, ["hello", "/exit"])
    with pytest.raises(SystemExit) as exc:
        main(["work", "--workspace", str(tmp_path)])
    assert exc.value.code == 0
    assert received == [expected]


def test_key_save_failure_keeps_session_usable_and_reports_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    options = RuntimeOptions()
    model = ScriptedModel([ModelResponse(content="done")])

    async def cannot_save(_key: str) -> Path:
        raise OSError("synthetic-private-key")

    monkeypatch.setattr(getpass, "getpass", lambda _prompt: "synthetic-private-key")
    stub_input(monkeypatch, ["hello", "/exit"])
    chat = InteractiveChat(
        workspace=tmp_path,
        runtime_factory=lambda: build_local_runtime(
            workspace=tmp_path, model=model, options=options
        ),
        model_label="test",
        options=options,
        cost_reportable=False,
        credential_factory=lambda _key: build_local_runtime(
            workspace=tmp_path, model=model, options=options
        ),
        credential_required="TEST_API_KEY",
        credential_saver=cannot_save,
    )
    assert chat.run() == 0
    assert model.requests
    output = capsys.readouterr().out
    assert "could not be saved" in output
    assert "synthetic-private-key" not in output
