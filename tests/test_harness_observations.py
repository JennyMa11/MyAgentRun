"""Observe the full disclosure boundary, including truncation and durable output."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from myagentrun.adapters import ScriptedModel
from myagentrun.composition import RuntimeOptions, build_local_runtime
from myagentrun.domain import (
    Event,
    JsonValue,
    ModelResponse,
    Role,
    RunStatus,
    ToolCall,
    ToolDefinition,
    ToolStatus,
    redact_text,
)
from myagentrun.domain.verification import VerificationConfig
from myagentrun.runtime import EventBus
from myagentrun.tools import (
    LocalArtifactStore,
    PermissionPolicy,
    ToolError,
    ToolRegistry,
    ToolRuntime,
)
from myagentrun.tools.builtin import EmptyInput

_CANARY = "synthetic_disclosure_marker"


class _Request(BaseModel):
    api_key: str


class _LargeTool:
    definition = ToolDefinition("report", "Large structured result", {})
    input_model = _Request

    async def execute(self, arguments: BaseModel) -> JsonValue:
        assert isinstance(arguments, _Request)
        assert arguments.api_key == _CANARY
        return {
            "details": {
                "api-key": _CANARY,
                "authorization": f"Bearer {_CANARY}",
                "accessToken": _CANARY,
                "MYAGENTRUN_PROVIDER_API_KEY": _CANARY,
            },
            "stdout": f"password='{_CANARY} tail'\n" + "noise" * 1200,
            "stderr": f"AssertionError: api_key={_CANARY}",
            "exit_code": 1,
            "timed_out": False,
        }


def _runtime(root: Path, bus: EventBus, limit: int) -> ToolRuntime:
    registry = ToolRegistry()
    registry.register(_LargeTool())
    return ToolRuntime(
        registry,
        PermissionPolicy(),
        bus,
        max_output_chars=limit,
        artifacts=LocalArtifactStore(root),
    )


def _request() -> ToolCall:
    return ToolCall("one", "report", {"api_key": _CANARY})


@pytest.mark.parametrize(
    "text",
    [
        f"api_key={_CANARY}",
        f'password="{_CANARY} tail"',
        f"password='{_CANARY} tail'",
        f"secret={_CANARY}\nsecond",
        f"MYAGENTRUN_PROVIDER_API_KEY={_CANARY}",
        f"Authorization: Basic {_CANARY}\nAssertionError: end",
        f"credential={_CANARY}",
        f'password="{_CANARY} tail',
        f'prefix {{"PROVIDER_API_KEY": "{_CANARY}"}}',
    ],
)
def test_serialized_tool_text_redaction_is_json_safe_and_idempotent(text: str) -> None:
    payload = json.dumps({"result": {"stdout": text}, "status": "succeeded"})
    rendered = redact_text(payload)
    assert _CANARY not in rendered
    assert "tail" not in rendered
    assert json.loads(rendered)["status"] == "succeeded"
    assert redact_text(rendered) == rendered


def test_header_redaction_retains_the_next_diagnostic_and_non_credential_fields() -> None:
    payload = {
        "stderr": f"Authorization: Basic {_CANARY}\nAssertionError: end",
        "credential_source": "environment",
        "api_key_env": "MYAGENTRUN_PROVIDER_API_KEY",
    }
    sanitized = json.loads(redact_text(json.dumps(payload)))
    assert _CANARY not in str(sanitized)
    assert sanitized["stderr"].endswith("\nAssertionError: end")
    assert sanitized["credential_source"] == "environment"
    assert sanitized["api_key_env"] == "MYAGENTRUN_PROVIDER_API_KEY"


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [200, 20000])
async def test_observations_events_and_artifacts_are_sanitized_before_truncation(
    tmp_path: Path, limit: int
) -> None:
    bus = EventBus()
    events: list[Event] = []

    async def collect(event: Event) -> None:
        events.append(event)

    bus.subscribe("*", collect)
    call = _request()
    observed = await _runtime(tmp_path, bus, limit).execute(call, "run_1", 1)
    assert observed.status is ToolStatus.SUCCEEDED
    assert call.arguments["api_key"] == _CANARY
    assert _CANARY not in str(observed.result)
    assert _CANARY not in str(observed.effective_call)
    assert _CANARY not in str(events)
    assert len(json.dumps(observed.result, ensure_ascii=False)) <= limit
    if observed.truncated:
        [reference] = observed.artifacts
        path = tmp_path / reference
        assert path.parent == tmp_path / ".myagentrun" / "artifacts" / "run_1"
        if os.name == "posix":
            assert path.stat().st_mode & 0o077 == 0
        output = path.read_text()
        assert _CANARY not in output
        assert "tail" not in json.loads(output)["stdout"]
        assert json.loads(output)["details"]["api-key"] == "[REDACTED]"
    else:
        assert not observed.artifacts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "part", [".myagentrun", ".myagentrun/artifacts", ".myagentrun/artifacts/run"]
)
async def test_artifact_links_do_not_redirect_output_or_hide_command_outcome(
    tmp_path: Path, part: str
) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    link = workspace / part
    link.parent.mkdir(parents=True)
    link.symlink_to(outside, target_is_directory=True)
    observed = await _runtime(workspace, EventBus(), 220).execute(_request(), "run", 1)
    assert not list(outside.iterdir())
    assert observed.status is ToolStatus.SUCCEEDED
    assert observed.truncated
    assert not observed.artifacts
    assert "unavailable" in observed.summary
    assert isinstance(observed.result, dict)
    assert observed.result["exit_code"] == 1


@pytest.mark.asyncio
async def test_unsafe_run_names_cannot_write_output_elsewhere(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name in ("../../../other", str(tmp_path / "absolute"), "a/b", "..", "a\\b", ""):
        observed = await _runtime(workspace, EventBus(), 220).execute(_request(), name, 1)
        assert not observed.artifacts
    assert await asyncio.to_thread(lambda: list(tmp_path.rglob("*"))) == [workspace]


@pytest.mark.asyncio
async def test_side_effecting_error_cannot_advertise_automatic_retry() -> None:
    attempts = []

    class Effect:
        definition = ToolDefinition("effect", "Effect", {}, side_effects=True)
        input_model = EmptyInput

        async def execute(self, arguments: BaseModel) -> JsonValue:
            del arguments
            attempts.append("attempt")
            raise ToolError("transient", f"password={_CANARY} " + "x" * 1000, retryable=True)

    registry = ToolRegistry()
    registry.register(Effect())
    observation = await ToolRuntime(
        registry, PermissionPolicy(), EventBus(), max_retries=3, max_output_chars=100
    ).execute(ToolCall("e", "effect", {}), "r", 1)
    assert attempts == ["attempt"]
    assert not observation.retryable
    assert observation.error is not None
    assert _CANARY not in observation.error.message
    assert len(observation.error.message) <= 100
    assert observation.truncated


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [40, 55, 100, 160, 256, 2048])
async def test_small_limits_preserve_the_real_process_outcome_when_it_fits(
    tmp_path: Path, limit: int
) -> None:
    observation = await _runtime(tmp_path, EventBus(), limit).execute(_request(), "small", 1)
    assert observation.status is ToolStatus.SUCCEEDED
    assert isinstance(observation.result, dict)
    assert observation.result["exit_code"] == 1
    assert observation.result["timed_out"] is False
    assert len(json.dumps(observation.result, ensure_ascii=False)) <= limit


@pytest.mark.asyncio
@pytest.mark.e2e
async def test_noisy_visible_check_gives_the_agent_a_repairable_tail_without_credentials(
    tmp_path: Path,
) -> None:
    (tmp_path / "check.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "if Path('value').read_text() != 'ok':\n"
        "    for i in range(24): print('ERROR noisy line', i, file=sys.stderr)\n"
        f"    print('api_key={_CANARY}', file=sys.stderr)\n"
        "    print('AssertionError: midnight should wrap to zero', file=sys.stderr)\n"
        "    sys.exit(1)\n"
    )
    (tmp_path / "value").write_text("bad")
    model = ScriptedModel(
        [
            ModelResponse("candidate"),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        "fix",
                        "patch_file",
                        {"path": "value", "expected": "bad", "replacement": "ok"},
                    ),
                )
            ),
            ModelResponse("fixed"),
        ]
    )
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=model,
        options=RuntimeOptions(
            allow_shell=True,
            allow_write=True,
            allowed_commands=frozenset({Path(sys.executable).name}),
            verification=VerificationConfig(
                (sys.executable, "-I", "-B", "check.py"), "midnight_v1"
            ),
            tool_output_limit=240,
        ),
    )
    events: list[Event] = []

    async def collect(event: Event) -> None:
        events.append(event)

    runtime.events.subscribe("*", collect)
    result = await runtime.agent.run("fix a boundary")
    assert result.status is RunStatus.FINISHED, result.failure_reason
    feedback = next(m.content for m in model.requests[1].messages if m.name == "extension_feedback")
    assert "AssertionError: midnight should wrap to zero" in feedback
    assert len(feedback) <= 4096
    assert "['" not in feedback
    assert [
        e.data["runtime_verification"] for e in events if e.name == "runtime_verification_completed"
    ] == ["failed", "passed"]
    assert _CANARY not in str(events)
    assert _CANARY not in str(model.requests)
    assert _CANARY not in str(result.history)
    for m in result.history:
        if m.role is Role.TOOL:
            payload = json.loads(m.content)
            for ref in payload["artifacts"]:
                assert _CANARY not in (tmp_path / ref).read_text()


@pytest.mark.asyncio
@pytest.mark.e2e
async def test_partial_process_status_never_certifies_a_pass(tmp_path: Path) -> None:
    model = ScriptedModel([ModelResponse("candidate")])
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=model,
        options=RuntimeOptions(
            allow_shell=True,
            allowed_commands=frozenset({Path(sys.executable).name}),
            verification=VerificationConfig(
                (sys.executable, "-I", "-B", "-c", "print('noise'*500)"), "visible_v1"
            ),
            tool_output_limit=12,
        ),
    )
    result = await runtime.agent.run("check")
    assert result.status is RunStatus.FAILED
    assert result.failure_reason == "verification_result_invalid"
