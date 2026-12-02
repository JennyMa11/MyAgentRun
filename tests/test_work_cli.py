"""Work command integration tests with scripted models."""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
from collections.abc import Mapping
from pathlib import Path

import pytest

import myagentrun.commands.interactive as interactive_command
from interactive_cli_support import run_scripted_chat, stub_input, stub_model
from myagentrun.adapters.memory import SQLiteMemoryStore
from myagentrun.cli import main
from myagentrun.commands.runtime import _compose_runtime
from myagentrun.composition import LocalRuntime
from myagentrun.config import ResolvedConfig
from myagentrun.domain import Event, ModelResponse, Role, ToolCall
from myagentrun.ports import Model


@pytest.mark.e2e
def test_interactive_harness_reads_patches_and_runs_tests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (tmp_path / "test_calc.py").write_text(
        "import unittest\nfrom calc import add\n"
        "class TestAdd(unittest.TestCase):\n"
        "    def test_sum(self):\n        self.assertEqual(add(2, 3), 5)\n"
    )
    script = tmp_path / "responses.json"
    script.write_text(
        json.dumps(
            [
                {
                    "tool_calls": [
                        {"call_id": "r", "name": "read_file", "arguments": {"path": "calc.py"}}
                    ]
                },
                {
                    "tool_calls": [
                        {
                            "call_id": "p",
                            "name": "patch_file",
                            "arguments": {
                                "path": "calc.py",
                                "expected": "a - b",
                                "replacement": "a + b",
                            },
                        }
                    ]
                },
                {"tool_calls": [{"call_id": "t", "name": "test", "arguments": {}}]},
                {"content": "Fixed and tested."},
                {"content": "The earlier change replaced subtraction with addition."},
            ]
        )
    )
    stub_input(monkeypatch, ["fix it", "what changed?", "/exit"])
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "work",
                "--workspace",
                str(tmp_path),
                "--script",
                str(script),
                "--test-command",
                "python -m unittest discover -s .",
                "--approval-mode",
                "configured",
            ]
        )
    assert exc.value.code == 0
    assert "a + b" in (tmp_path / "calc.py").read_text()
    out = capsys.readouterr().out
    assert "test: passed" in out
    traces = [
        json.loads(line)
        for p in (tmp_path / ".myagentrun/traces").glob("*.jsonl")
        for line in p.read_text().splitlines()
    ]
    test_events = [
        e for e in traces if e["name"] == "tool_call_completed" and e["data"]["tool"] == "test"
    ]
    assert test_events[0]["data"]["result"]["exit_code"] == 0
    assert "Verification: passed" in out
    assert "Changed: calc.py" in out


def test_work_loads_project_instructions_and_keeps_latest_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "AGENTS.md").write_text("Keep public function signatures unchanged.")
    model = stub_model(monkeypatch, [ModelResponse(content="one"), ModelResponse(content="two")])
    stub_input(monkeypatch, ["/tools", "inspect", "now explain", "/exit"])
    with pytest.raises(SystemExit) as exc:
        main(["work", "--workspace", str(tmp_path), "--script", "offline.json"])
    assert exc.value.code == 0
    request = model.requests[-1]
    assert any("Keep public function signatures unchanged." in m.content for m in request.messages)
    assert any(m.content == "now explain" for m in request.messages)
    names = {t.name for t in request.tools}
    assert {"list_files", "patch_file", "read_file", "shell"} <= names
    assert "test" not in names
    assert "Execution backend: local" in request.messages[0].content
    assert "same host machine" in request.messages[0].content
    output = capsys.readouterr().out
    assert "Registered tools:" in output
    assert "patch_file" in output
    assert "shell" in output.split("Registered tools:", 1)[1].splitlines()[0]


@pytest.mark.integration
@pytest.mark.parametrize("command", ["run", "work"])
def test_cli_opt_in_seals_automation_candidates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    command: str,
) -> None:
    workspace, private = tmp_path / "workspace", tmp_path / "private"
    workspace.mkdir()
    private.mkdir()
    policy, database = private / "automation.json", private / "memory.sqlite3"
    policy.write_text(
        '{"schema_version":"1.0","project_id":"project_one","applicable_version":"v1",'
        '"operator_id":"operator","enabled":true,"rules":[]}'
    )
    policy.chmod(0o600)
    config = workspace / "memory.toml"
    config.write_text(f"""enabled_tools=["read_file"]
[memory]
project_id="project_one"
applicable_version="v1"
database={json.dumps(str(database))}
storage_root={json.dumps(str(private))}
""")

    async def migrate() -> None:
        store = SQLiteMemoryStore(database, allowed_root=private, workspace=workspace)
        await store.migrate_automation()
        await store.close()

    asyncio.run(migrate())
    stub_model(
        monkeypatch,
        [
            ModelResponse(tool_calls=(ToolCall("probe", "read_file", {"path": "not_present"}),)),
            ModelResponse("Task complete."),
        ],
    )
    if command == "work":
        persisted = threading.Event()

        def observe_runtime(
            args: argparse.Namespace,
            workspace: Path,
            model: Model,
            resolved: ResolvedConfig,
            *,
            environ: Mapping[str, str] | None = None,
        ) -> LocalRuntime:
            runtime = _compose_runtime(args, workspace, model, resolved, environ=environ)

            async def observe(event: Event) -> None:
                if (
                    event.data.get("phase") == "seal_memory_candidates"
                    and event.data.get("status") == "succeeded"
                ):
                    persisted.set()

            runtime.events.subscribe("memory_automation_phase_completed", observe)
            return runtime

        def prompt(prompt: str = "") -> str:
            del prompt
            if started.is_set():
                assert persisted.wait(5)
                return "/exit"
            started.set()
            return "Inspect the missing file."

        started = threading.Event()
        monkeypatch.setattr(interactive_command, "_compose_runtime", observe_runtime)
        monkeypatch.setattr("builtins.input", prompt)
    task = ["Inspect the missing file."] if command == "run" else ["--no-allow-shell"]
    with pytest.raises(SystemExit) as exc:
        main(
            [
                command,
                *task,
                "--config",
                str(config),
                "--workspace",
                str(workspace),
                "--script",
                "offline.json",
                "--memory-automation-policy",
                str(policy),
            ]
        )
    assert exc.value.code == 0

    async def check() -> None:
        store = SQLiteMemoryStore(database, allowed_root=private, workspace=workspace)
        facts = await store.pending_candidates("project_one", "v1")
        assert len(facts) == 1
        assert facts[0].outcome == "tool_failed"
        assert "not_present" not in repr(facts)
        await store.close()

    asyncio.run(check())
    trace = (private / "memory-candidates.jsonl").read_text()
    assert "memory_automation_phase_completed" in trace


@pytest.mark.integration
def test_work_default_shell_runs_an_allowlisted_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = stub_model(
        monkeypatch,
        [
            ModelResponse(
                tool_calls=(
                    ToolCall("command", "shell", {"argv": ["python3", "-c", "print(888)"]}),
                )
            ),
            ModelResponse(content="command completed"),
        ],
    )
    stub_input(monkeypatch, ["run the command", "/exit"])
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "work",
                "--workspace",
                str(tmp_path),
                "--script",
                "offline.json",
                "--approval-mode",
                "configured",
            ]
        )
    assert exc.value.code == 0
    assert "shell" in {t.name for t in model.requests[0].tools}
    assert any(m.role is Role.TOOL and "888" in m.content for m in model.requests[-1].messages)
    assert "shell: succeeded" in capsys.readouterr().out


def test_work_can_disable_the_default_shell(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stub_model(monkeypatch, [ModelResponse(content="ok")])
    stub_input(monkeypatch, ["/tools", "/exit"])
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "work",
                "--workspace",
                str(tmp_path),
                "--script",
                "offline.json",
                "--no-allow-shell",
            ]
        )
    assert exc.value.code == 0
    tools_line = capsys.readouterr().out.split("Registered tools:", 1)[1].splitlines()[0]
    assert "shell" not in tools_line


@pytest.mark.integration
def test_work_explicit_shell_grant_executes_a_model_selected_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = stub_model(
        monkeypatch,
        [
            ModelResponse(
                tool_calls=(ToolCall("command", "shell", {"argv": ["python", "-c", "print(777)"]}),)
            ),
            ModelResponse(content="command completed"),
        ],
    )
    stub_input(monkeypatch, ["/tools", "run the command", "/exit"])
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "work",
                "--workspace",
                str(tmp_path),
                "--script",
                "offline.json",
                "--allow-shell",
                "--allow-command",
                "python",
                "--approval-mode",
                "configured",
            ]
        )
    assert exc.value.code == 0
    assert "shell" in {t.name for t in model.requests[0].tools}
    assert any(m.role is Role.TOOL and "777" in m.content for m in model.requests[-1].messages)
    output = capsys.readouterr().out
    assert "shell" in output.split("Registered tools:", 1)[1].splitlines()[0]
    assert "shell: succeeded" in output


def test_work_outline_request_preserves_scope_and_treats_missing_instructions_as_optional(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    task = "我现在想做一个个人的简单网页，可以先给出我一个大纲吗"  # noqa: RUF001 - actual Chinese input
    model = stub_model(monkeypatch, [ModelResponse(content="outline")])
    stub_input(monkeypatch, [task, "/exit"])
    with pytest.raises(SystemExit) as exc:
        main(["work", "--workspace", str(tmp_path), "--script", "offline.json"])
    assert exc.value.code == 0
    request = model.requests[0]
    assert any(m.role is Role.USER and m.content == task for m in request.messages)
    prompt = request.messages[0].content
    assert "latest user request" in prompt
    assert "outline" in prompt
    assert "do not edit files" in prompt
    assert "personal website" in prompt
    assert "terminal coding assistant" in prompt
    assert "1-3 short sentences" in prompt
    assert "Do not repeat tool logs" in prompt
    assert "When the user requests detail" in prompt
    assert not any(m.name == "plan_state" for m in request.messages)
    instructions = next(m for m in request.messages if m.name == "workspace_instructions")
    assert "optional" in instructions.content
    output = capsys.readouterr().out
    assert f"Request: {task}" in output
    assert "optional AGENTS.md not found" in output
    assert "read_file: failed" not in output
    assert not list(tmp_path.glob("*.html"))


def test_optional_instruction_status_does_not_hide_an_explicit_read_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stub_model(
        monkeypatch,
        [
            ModelResponse(tool_calls=(ToolCall("explicit", "read_file", {"path": "AGENTS.md"}),)),
            ModelResponse(content="file absent"),
        ],
    )
    stub_input(monkeypatch, ["read AGENTS.md", "/exit"])
    run_scripted_chat(tmp_path)
    assert "read_file: failed" in capsys.readouterr().out


def test_work_can_explicitly_enable_the_editing_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = stub_model(monkeypatch, [ModelResponse(content="ok")])
    stub_input(monkeypatch, ["inspect code", "/exit"])
    with pytest.raises(SystemExit) as exc:
        main(["work", "--workspace", str(tmp_path), "--script", "offline.json", "--local-first"])
    assert exc.value.code == 0
    assert any(m.name == "plan_state" for m in model.requests[0].messages)


def test_work_respects_explicit_readonly_and_does_not_follow_instruction_symlink(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("OUTSIDE_INSTRUCTIONS")
    (workspace / "AGENTS.md").symlink_to(outside)
    model = stub_model(monkeypatch, [ModelResponse(content="ok")])
    stub_input(monkeypatch, ["inspect", "/exit"])
    with pytest.raises(SystemExit) as exc:
        main(
            ["work", "--workspace", str(workspace), "--script", "offline.json", "--no-allow-write"]
        )
    assert exc.value.code == 0
    request = model.requests[0]
    assert "OUTSIDE_INSTRUCTIONS" not in "\n".join(m.content for m in request.messages)
    assert "patch_file" not in {t.name for t in request.tools}
    output = capsys.readouterr().out
    assert "AGENTS.md" in output
    assert "read_file: failed" in output


@pytest.mark.integration
def test_terminal_reports_failed_test_and_invalidates_verification_after_edit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "calc.py").write_text("before")
    stub_model(
        monkeypatch,
        [
            ModelResponse(tool_calls=(ToolCall("t", "test", {}),)),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        "p",
                        "patch_file",
                        {
                            "path": "calc.py",
                            "expected": "before",
                            "replacement": "after",
                        },
                    ),
                )
            ),
            ModelResponse(content="All tests passed."),
        ],
    )
    stub_input(monkeypatch, ["edit", "/exit"])
    run_scripted_chat(
        tmp_path,
        "--allow-write",
        "--allow-shell",
        "--allow-command",
        "python",
        "--test-command",
        "python -c 'raise SystemExit(1)'",
    )
    output = capsys.readouterr().out
    assert "test: failed (exit 1)" in output
    assert "Verification: not run after the latest edit" in output


@pytest.mark.integration
def test_manual_test_feedback_is_available_to_the_followup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = stub_model(monkeypatch, [ModelResponse(content="explanation")])
    stub_input(monkeypatch, ["/test", "explain the result", "/exit"])
    run_scripted_chat(
        tmp_path,
        "--allow-shell",
        "--allow-command",
        "python",
        "--test-command",
        "python -c 'print(123)'",
    )
    assert any(
        m.name == "verification_status" and "123" in m.content for m in model.requests[0].messages
    )


def test_workspace_preparation_spends_tool_budget_before_model_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "AGENTS.md").write_text("project instructions")
    model = stub_model(monkeypatch, [ModelResponse(content="must not run")])
    stub_input(monkeypatch, ["inspect", "/exit"])
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "work",
                "--workspace",
                str(tmp_path),
                "--script",
                "offline.json",
                "--max-tool-calls",
                "1",
            ]
        )
    assert exc.value.code == 0
    assert model.requests == []
    assert "budget_exhausted" in capsys.readouterr().out
    events = [
        json.loads(line)
        for path in (tmp_path / ".myagentrun/traces").glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    calls = [e for e in events if e["name"] == "tool_call_completed"]
    assert len(calls) == 1
    assert calls[0]["data"]["tool"] == "read_file"


def test_truncated_project_instructions_stop_before_model_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "AGENTS.md").write_text("RULE " * 6000)
    model = stub_model(monkeypatch, [ModelResponse(content="must not run")])
    stub_input(monkeypatch, ["inspect", "/exit"])
    with pytest.raises(SystemExit) as exc:
        main(["work", "--workspace", str(tmp_path), "--script", "offline.json"])
    assert exc.value.code == 0
    assert model.requests == []
    assert "AGENTS.md exceeds the instruction limit" in capsys.readouterr().out
