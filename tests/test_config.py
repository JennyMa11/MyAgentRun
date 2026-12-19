"""Layered configuration precedence, coercion, and validation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from myagentrun.cli import main
from myagentrun.config import (
    ConfigError,
    environment_overrides,
    load_config_file,
    resolve_config,
)
from myagentrun.domain import PhoenixConfig, TokenUsage


def _config(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "myagentrun.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_defaults_apply_when_no_layer_is_present() -> None:
    resolved = resolve_config()

    assert resolved.options.context_strategy == "full"
    assert resolved.options.allow_write is False
    assert resolved.options.allow_shell is False
    assert resolved.options.allowed_commands == frozenset({"git"})
    assert resolved.budget.max_steps == 50
    assert resolved.options.network.enabled is False
    assert resolved.sources == {}


def test_phoenix_is_off_by_default_and_resolves_from_the_config_file(tmp_path: Path) -> None:
    assert resolve_config().options.phoenix is None
    path = _config(
        tmp_path,
        "[myagentrun]\n"
        "phoenix_enabled = true\n"
        'phoenix_endpoint = "http://127.0.0.1:6006"\n'
        'phoenix_project = "harness-a"\n'
        "phoenix_capture_content = false\n",
    )

    resolved = resolve_config(config_path=path)

    assert resolved.options.phoenix == PhoenixConfig(
        endpoint="http://127.0.0.1:6006",
        project_name="harness-a",
        capture_content=False,
    )
    assert resolved.sources["phoenix_enabled"] == "config"


def test_phoenix_settings_follow_cli_environment_file_precedence(tmp_path: Path) -> None:
    path = _config(tmp_path, '[myagentrun]\nphoenix_endpoint = "http://file:6006"\n')

    resolved = resolve_config(
        config_path=path,
        environ={
            "MYAGENTRUN_PHOENIX_ENABLED": "true",
            "MYAGENTRUN_PHOENIX_ENDPOINT": "http://env:6006",
        },
        cli={"phoenix_endpoint": "http://cli:6006"},
    )

    assert resolved.options.phoenix is not None
    assert resolved.options.phoenix.endpoint == "http://cli:6006"
    assert resolved.sources["phoenix_endpoint"] == "cli"
    assert resolved.sources["phoenix_enabled"] == "env"


def test_invalid_phoenix_endpoint_is_reported_as_a_config_error() -> None:
    with pytest.raises(ConfigError, match="phoenix endpoint"):
        resolve_config(cli={"phoenix_enabled": True, "phoenix_endpoint": "ftp://localhost:6006"})


def test_config_file_layer_is_read_from_the_myagentrun_table(tmp_path: Path) -> None:
    path = _config(
        tmp_path,
        '[myagentrun]\ncontext_strategy = "sliding"\nallow_write = true\nmax_steps = 7\n',
    )

    resolved = resolve_config(config_path=path)

    assert resolved.options.context_strategy == "sliding"
    assert resolved.options.allow_write is True
    assert resolved.budget.max_steps == 7
    assert resolved.sources["context_strategy"] == "config"
    assert resolved.sources["max_steps"] == "config"


def test_config_file_without_a_section_is_accepted(tmp_path: Path) -> None:
    path = _config(tmp_path, 'context_strategy = "summary"\n')

    assert load_config_file(path) == {"context_strategy": "summary"}


def test_absent_config_paths_yield_an_empty_mapping(tmp_path: Path) -> None:
    assert load_config_file(None) == {}
    assert load_config_file(tmp_path / "missing.toml") == {}


def test_invalid_toml_raises_config_error(tmp_path: Path) -> None:
    path = _config(tmp_path, "not = = valid toml\n")

    with pytest.raises(ConfigError, match="invalid configuration file"):
        load_config_file(path)


def test_non_table_section_is_rejected(tmp_path: Path) -> None:
    path = _config(tmp_path, 'myagentrun = "not a table"\n')

    with pytest.raises(ConfigError, match="must be a table"):
        load_config_file(path)


def test_environment_overrides_are_typed() -> None:
    overrides = environment_overrides(
        {
            "MYAGENTRUN_CONTEXT_STRATEGY": "retrieval",
            "MYAGENTRUN_ALLOW_WRITE": "YES",
            "MYAGENTRUN_ALLOW_SHELL": "off",
            "MYAGENTRUN_MAX_STEPS": "3",
            "MYAGENTRUN_MAX_TOOL_CALLS": "9",
            "MYAGENTRUN_MAX_SECONDS": "12.5",
            "MYAGENTRUN_TOOL_OUTPUT_LIMIT": "4096",
        }
    )

    assert overrides == {
        "context_strategy": "retrieval",
        "allow_write": True,
        "allow_shell": False,
        "max_steps": 3,
        "max_tool_calls": 9,
        "max_duration_seconds": 12.5,
        "tool_output_limit": 4096,
    }


def test_unrecognised_environment_variables_are_ignored() -> None:
    assert environment_overrides({"MYAGENTRUN_UNKNOWN": "1", "PATH": "/bin"}) == {}


@pytest.mark.parametrize("raw", ["maybe", "", "2"])
def test_invalid_boolean_environment_value_raises(raw: str) -> None:
    with pytest.raises(ConfigError, match="must be a boolean"):
        environment_overrides({"MYAGENTRUN_ALLOW_WRITE": raw})


@pytest.mark.parametrize(
    ("variable", "raw"),
    [("MYAGENTRUN_MAX_STEPS", "many"), ("MYAGENTRUN_MAX_SECONDS", "soon")],
)
def test_invalid_numeric_environment_value_raises(variable: str, raw: str) -> None:
    with pytest.raises(ConfigError, match="must be a"):
        environment_overrides({variable: raw})


def test_cli_beats_environment_beats_config_beats_default(tmp_path: Path) -> None:
    path = _config(
        tmp_path,
        '[myagentrun]\ncontext_strategy = "summary"\nmax_steps = 11\ntool_output_limit = 111\n',
    )

    resolved = resolve_config(
        cli={"context_strategy": "retrieval", "tool_output_limit": 999},
        environ={
            "MYAGENTRUN_CONTEXT_STRATEGY": "sliding",
            "MYAGENTRUN_MAX_STEPS": "22",
            "MYAGENTRUN_TOOL_OUTPUT_LIMIT": "222",
        },
        config_path=path,
    )

    assert resolved.options.context_strategy == "retrieval"
    assert resolved.sources["context_strategy"] == "cli"
    assert resolved.budget.max_steps == 22
    assert resolved.sources["max_steps"] == "env"
    assert resolved.options.tool_output_limit == 999
    assert resolved.sources["tool_output_limit"] == "cli"


def test_none_cli_values_do_not_shadow_lower_layers(tmp_path: Path) -> None:
    path = _config(tmp_path, '[myagentrun]\ncontext_strategy = "summary"\n')

    resolved = resolve_config(cli={"context_strategy": None}, config_path=path)

    assert resolved.options.context_strategy == "summary"
    assert resolved.sources["context_strategy"] == "config"


def test_unknown_config_key_is_rejected(tmp_path: Path) -> None:
    path = _config(tmp_path, "[myagentrun]\nnot_a_field = 1\n")

    with pytest.raises(ConfigError, match="invalid effective configuration"):
        resolve_config(config_path=path)


def test_out_of_range_config_value_is_rejected(tmp_path: Path) -> None:
    path = _config(tmp_path, "[myagentrun]\ntool_max_retries = 99\n")

    with pytest.raises(ConfigError, match="invalid effective configuration"):
        resolve_config(config_path=path)


def test_network_rules_become_a_host_protocol_port_allowlist(tmp_path: Path) -> None:
    path = _config(
        tmp_path,
        "[myagentrun]\n\n"
        "[[myagentrun.network_rules]]\n"
        'host = "pypi.org"\n'
        'protocol = "tcp"\n'
        "ports = [443]\n",
    )

    resolved = resolve_config(config_path=path)

    assert resolved.options.network.enabled is True
    assert resolved.options.network.authorizes("pypi.org", protocol="tcp", port=443) is True
    assert resolved.options.network.authorizes("pypi.org", protocol="tcp", port=80) is False
    assert resolved.options.network.authorizes("pypi.org", protocol="udp", port=443) is False
    assert resolved.options.network.authorizes("evil.example", protocol="tcp", port=443) is False


def test_pricing_is_resolved_into_a_rate_card(tmp_path: Path) -> None:
    path = _config(
        tmp_path,
        "[myagentrun]\ninput_usd_per_million = 3.0\noutput_usd_per_million = 15.0\n",
    )

    resolved = resolve_config(config_path=path)

    assert resolved.options.pricing.cost_usd(TokenUsage(1_000_000, 0)) == pytest.approx(3.0)
    assert resolved.options.pricing.cost_usd(TokenUsage(0, 1_000_000)) == pytest.approx(15.0)


def test_budget_layer_is_independent_of_runtime_options(tmp_path: Path) -> None:
    path = _config(
        tmp_path,
        "[myagentrun]\nmax_steps = 4\nmax_tool_calls = 6\nmax_seconds = 30\n",
    )

    budget = resolve_config(config_path=path).budget

    assert budget.max_steps == 4
    assert (budget.max_tool_calls, budget.max_duration_seconds) == (6, 30.0)


def test_named_profile_merges_below_environment_and_cli(tmp_path: Path) -> None:
    path = _config(
        tmp_path,
        "[myagentrun]\nmax_steps = 20\n"
        '[profiles.review]\ncontext_strategy = "summary"\nmax_steps = 4\n'
        'enabled_tools = ["read_file", "search"]\n',
    )
    resolved = resolve_config(
        config_path=path,
        profile="review",
        environ={"MYAGENTRUN_MAX_STEPS": "8"},
        cli={"recent_messages": 3},
    )
    assert resolved.profile == "review"
    assert resolved.options.context_strategy == "summary"
    assert resolved.sources["context_strategy"] == "profile:review"
    assert resolved.options.enabled_tools == frozenset({"read_file", "search"})
    assert resolved.budget.max_steps == 8
    assert resolved.options.recent_messages == 3


def test_profile_selection_cli_over_environment_over_file(tmp_path: Path) -> None:
    path = _config(
        tmp_path,
        '[myagentrun]\nprofile = "a"\n[profiles.a]\nmax_steps = 1\n[profiles.b]\nmax_steps = 2\n',
    )
    assert resolve_config(config_path=path).budget.max_steps == 1
    assert (
        resolve_config(config_path=path, environ={"MYAGENTRUN_PROFILE": "b"}).budget.max_steps == 2
    )
    assert (
        resolve_config(
            config_path=path, profile="a", environ={"MYAGENTRUN_PROFILE": "b"}
        ).budget.max_steps
        == 1
    )


def test_unknown_profile_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="unknown configuration profile"):
        resolve_config(config_path=_config(tmp_path, "[myagentrun]\n"), profile="missing")


def test_profiles_are_validated_even_if_not_selected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="invalid configuration profile"):
        resolve_config(config_path=_config(tmp_path, "[profiles.broken]\nallow_wirte = true\n"))


def test_extended_environment_options_use_json_arrays() -> None:
    resolved = resolve_config(
        environ={
            "MYAGENTRUN_ENABLED_TOOLS": '["read_file"]',
            "MYAGENTRUN_ALLOWED_COMMANDS": '["git", "python"]',
            "MYAGENTRUN_DENIED_TOOLS": '["git"]',
            "MYAGENTRUN_SLIDING_WINDOW": "7",
            "MYAGENTRUN_RECENT_MESSAGES": "4",
            "MYAGENTRUN_REFLECTION_ENABLED": "true",
            "MYAGENTRUN_DETAILED_TOOL_FEEDBACK": "false",
            "MYAGENTRUN_SYSTEM_PROMPT": "Custom instructions.",
        }
    )
    assert resolved.options.enabled_tools == frozenset({"read_file"})
    assert resolved.options.denied_tools == frozenset({"git"})
    assert resolved.options.allowed_commands == frozenset({"git", "python"})
    assert resolved.options.sliding_window == 7
    assert resolved.options.recent_messages == 4
    assert resolved.options.reflection_enabled is True
    assert resolved.options.detailed_tool_feedback is False
    assert resolved.options.system_prompt == "Custom instructions."


@pytest.mark.parametrize("raw", ["git,python", '"git"', "{}"])
def test_invalid_environment_list_is_rejected(raw: str) -> None:
    with pytest.raises(ConfigError, match="JSON array"):
        environment_overrides({"MYAGENTRUN_ALLOWED_COMMANDS": raw})


@pytest.mark.parametrize("permission", ["fs.write", "process.exec"])
def test_extra_permissions_cannot_bypass_dedicated_write_or_shell_flags(permission: str) -> None:
    with pytest.raises(ConfigError, match="reserved permissions"):
        resolve_config(cli={"extra_permissions": [permission]})


def test_collaboration_options_are_layered_and_can_be_disabled(tmp_path: Path) -> None:
    path = _config(
        tmp_path, "[profiles.team]\nmulti_agent_enabled = true\nsubagent_max_agents = 6\n"
    )
    resolved = resolve_config(
        config_path=path,
        profile="team",
        environ={"MYAGENTRUN_SUBAGENT_MAX_PARALLEL": "3", "MYAGENTRUN_SUBAGENT_MAX_SECONDS": "15"},
        cli={"multi_agent_enabled": False},
    )
    assert resolved.options.multi_agent_enabled is False
    assert resolved.options.subagent_max_agents == 6
    assert resolved.options.subagent_max_parallel == 3
    assert resolved.options.subagent_max_seconds == 15


@pytest.mark.parametrize(
    "field", ["subagent_max_agents", "subagent_max_parallel", "subagent_max_tokens"]
)
def test_invalid_collaboration_limit_is_rejected(field: str) -> None:
    with pytest.raises(ConfigError, match="invalid effective configuration"):
        resolve_config(cli={field: 0})


def test_verification_is_explicit_fixed_configuration(tmp_path: Path) -> None:
    path = _config(
        tmp_path,
        '[myagentrun.verification]\nargv = ["python", "check.py"]\n'
        'criterion_version = "visible_v1"\ncwd = "checks"\ntimeout_seconds = 5\n',
    )
    resolved = resolve_config(config_path=path)
    verification = resolved.options.verification
    assert verification is not None
    assert verification.argv == ("python", "check.py")
    assert verification.criterion_version == "visible_v1"
    assert verification.cwd == "checks"
    assert verification.timeout_seconds == 5
    assert resolved.sources["verification"] == "config"
    assert resolved.options.allow_shell is False
    assert resolve_config().options.verification is None


def test_invalid_verification_configuration_does_not_echo_command_secrets() -> None:
    with pytest.raises(ConfigError) as error:
        resolve_config(
            cli={
                "verification": {
                    "argv": ["C4NARY"],
                    "criterion_version": "visible_v1",
                    "cwd": "../outside",
                }
            }
        )
    assert "C4NARY" not in str(error.value)
    assert "workspace-relative" in str(error.value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("argv", "python check.py"),
        ("argv", []),
        ("argv", [""]),
        ("argv", ["python", "bad\x00argument"]),
        ("cwd", ".."),
        ("cwd", "/outside"),
        ("cwd", "nested\\other"),
        ("timeout_seconds", 0),
        ("timeout_seconds", 301),
        ("timeout_seconds", float("nan")),
        ("criterion_version", ""),
        ("max_repairs", 99),
    ],
)
def test_invalid_verification_settings_fail_closed(field: str, value: object) -> None:
    verification = {"argv": ["python", "check.py"], "criterion_version": "visible_v1", field: value}
    with pytest.raises(ConfigError):
        resolve_config(cli={"verification": verification})


def test_project_memory_is_explicit_private_configuration_and_default_off(tmp_path: Path) -> None:
    assert resolve_config().options.memory is None
    private = tmp_path / "private_not_created"
    resolved = resolve_config(
        cli={
            "memory": {
                "project_id": "project_one",
                "applicable_version": "v1",
                "database": str(private / "memory.sqlite3"),
                "storage_root": str(private),
                "evidence_root": str(private / "evidence"),
                "evidence_grants": [
                    {
                        "evidence_id": "teaching_one",
                        "document": {"path": "proof.json", "sha256": "a" * 64},
                    }
                ],
                "forbidden_content_sha256": ["b" * 64],
            }
        }
    )
    memory = resolved.options.memory
    assert memory is not None
    assert memory.project_id == "project_one"
    assert memory.applicable_version == "v1"
    assert memory.database == str(private / "memory.sqlite3")
    assert memory.storage_root == str(private)
    assert memory.evidence_grants[0].evidence_id == "teaching_one"
    assert memory.forbidden_content_sha256 == ("b" * 64,)
    assert resolved.sources["memory"] == "cli"
    assert not private.exists()


def test_memory_layers_can_explicitly_disable_or_replace_private_configuration(
    tmp_path: Path,
) -> None:
    private = tmp_path / "private_not_created"
    path = _config(
        tmp_path,
        f'''[myagentrun.memory]
project_id = "project_one"
applicable_version = "v1"
database = "{private}/memory.sqlite3"
storage_root = "{private}"
''',
    )
    disabled = resolve_config(config_path=path, environ={"MYAGENTRUN_MEMORY": "false"})
    assert disabled.options.memory is None
    assert disabled.sources["memory"] == "env"
    settings = {
        "project_id": "project_two",
        "applicable_version": "v2",
        "database": str(private / "other.sqlite3"),
        "storage_root": str(private),
    }
    cli = resolve_config(
        config_path=path, environ={"MYAGENTRUN_MEMORY": "false"}, cli={"memory": settings}
    )
    assert cli.options.memory is not None
    assert cli.options.memory.project_id == "project_two"
    assert cli.sources["memory"] == "cli"
    assert (
        resolve_config(
            environ={"MYAGENTRUN_MEMORY": json.dumps(settings)}, cli={"memory": False}
        ).options.memory
        is None
    )
    assert not private.exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("project_id", ""),
        ("project_id", "WrongProject"),
        ("applicable_version", ""),
        ("database", "relative.sqlite3"),
        ("storage_root", "relative"),
        ("evidence_root", "relative"),
        ("forbidden_content_sha256", ["fixture_config_canary"]),
        ("approved_by", "fixture_config_canary"),
        (
            "evidence_grants",
            [{"evidence_id": "one", "document": {"path": "proof.json", "sha256": "a" * 64}}],
        ),
    ],
)
def test_invalid_memory_configuration_fails_without_echoing_private_values(
    tmp_path: Path, field: str, value: object
) -> None:
    memory = {
        "project_id": "project_one",
        "applicable_version": "v1",
        "database": str(tmp_path / "private" / "memory.sqlite3"),
        "storage_root": str(tmp_path / "private"),
        field: value,
    }
    with pytest.raises(ConfigError) as caught:
        resolve_config(cli={"memory": memory})
    assert "fixture_config_canary" not in str(caught.value)


def test_removed_run_token_limit_requires_toml_migration(tmp_path: Path) -> None:
    path = _config(tmp_path, "[myagentrun]\nmax_tokens = 100\n")
    with pytest.raises(ConfigError, match="max_tokens"):
        resolve_config(config_path=path)

    resolved = resolve_config(
        environ={"MYAGENTRUN_MAX_TOKENS": "100", "MYAGENTRUN_CONTEXT_INPUT_BUDGET": "2048"}
    )
    assert "max_tokens" not in resolved.sources
    assert resolved.options.context_input_budget == 2048


@pytest.mark.parametrize("command", ["run", "work"])
def test_cli_rejects_the_removed_run_token_flag(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    positionals = ["task"] if command == "run" else []
    with pytest.raises(SystemExit) as exc:
        main([command, *positionals, "--max-tokens", "100"])
    assert exc.value.code == 2
    assert "unrecognized arguments: --max-tokens 100" in capsys.readouterr().err
