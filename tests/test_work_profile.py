"""Contracts for the explicit all-capabilities development launcher."""

from pathlib import Path

import pytest

from myagentrun.adapters import ScriptedModel
from myagentrun.composition import build_local_runtime
from myagentrun.config import resolve_config
from myagentrun.domain import ModelResponse
from myagentrun.work_profile import TOOLS, full_work_config


def test_full_work_profile_enables_tools_and_extensions(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "myagentrun.toml").write_text(
        '[myagentrun]\nmodel_profile = "openai"\nmodel = "glm-5.3-flash"\n'
        'endpoint = "https://moerouter.com/v1/chat/completions"\n'
        'api_key_env = "MYAGENTRUN_MOEROUTER_API_KEY"\n'
        "max_tokens = 1000000\nmax_steps = 200\nmax_tool_calls = 400\n"
        "max_seconds = 3600\n"
        "context_input_budget = 65536\n"
    )
    config = tmp_path / "work.toml"
    config.write_text(full_work_config(workspace, tmp_path / "private"))
    resolved = resolve_config(config_path=config, environ={})
    assert resolved.model_options == {
        "model_profile": "openai",
        "model": "glm-5.3-flash",
        "endpoint": "https://moerouter.com/v1/chat/completions",
        "api_key_env": "MYAGENTRUN_MOEROUTER_API_KEY",
    }
    options = resolved.options
    assert resolved.budget.max_tokens == 1_000_000
    assert resolved.budget.max_steps == 200
    assert resolved.budget.max_tool_calls == 400
    assert resolved.budget.max_duration_seconds == 3600
    assert options.context_input_budget == 65_536
    assert options.allow_shell
    assert options.allow_write
    assert options.approval_mode == "ask"
    assert options.sandbox_backend == "docker"
    assert options.enabled_tools is not None
    assert {
        "read_file",
        "write_file",
        "patch_file",
        "search",
        "grep",
        "list_files",
        "search_code",
        "find_symbol",
        "git",
        "shell",
        "test",
        "build",
        "load_skill",
        "propose_memory",
    } == options.enabled_tools
    assert options.skill_roots == ("examples/skills",)
    assert options.verification is not None
    assert options.verification.argv == options.test_command
    assert options.memory is not None
    assert options.memory.project_id == "myagentrun"
    assert Path(options.memory.database).parent == tmp_path / "private"
    assert not options.memory.evidence_grants
    assert not options.network.enabled
    assert not options.multi_agent_enabled
    assert not (tmp_path / "private").exists()


def test_full_work_profile_refuses_memory_inside_workspace(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outside"):
        full_work_config(tmp_path, tmp_path / "private")


def test_full_work_profile_rejects_memory_symlink_into_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(workspace, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        full_work_config(workspace, alias / "private")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_full_work_runtime_exposes_only_actor_tools(tmp_path: Path) -> None:
    workspace, private = tmp_path / "workspace", tmp_path / "private"
    workspace.mkdir()
    private.mkdir(mode=0o700)
    config = tmp_path / "work.toml"
    config.write_text(full_work_config(workspace, private))
    runtime = build_local_runtime(
        workspace=workspace,
        model=ScriptedModel([ModelResponse("done")]),
        options=resolve_config(config_path=config, environ={}).options,
    )
    try:
        assert {tool.name for tool in runtime.tools.definitions()} == set(TOOLS)
        assert runtime.memory_maintenance is not None
    finally:
        assert runtime.close is not None
        await runtime.close()
