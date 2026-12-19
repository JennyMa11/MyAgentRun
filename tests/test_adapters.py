"""Tests for deterministic model input and redacted traces."""

from __future__ import annotations

import io
import json
import urllib.error
from email.message import Message as Headers
from pathlib import Path

import pytest

from myagentrun.adapters import (
    CredentialRedactingModel,
    JsonlTraceWriter,
    ModelAdapterError,
    OpenAICompatibleModel,
    ScriptedModel,
)
from myagentrun.domain import (
    Event,
    Message,
    ModelRequest,
    ModelResponse,
    Role,
    TokenUsage,
    ToolCall,
)


@pytest.mark.asyncio
async def test_scripted_model_is_deterministic() -> None:
    response = ModelResponse(content="done")
    model = ScriptedModel([response])

    assert await model.complete(ModelRequest(())) == response
    with pytest.raises(RuntimeError, match="no responses"):
        await model.complete(ModelRequest(()))


@pytest.mark.asyncio
async def test_trace_writer_redacts_secret_fields(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    writer = JsonlTraceWriter(path)

    await writer.append(
        Event(
            "configured",
            "run",
            0,
            {
                "api_key": "should-not-leak",
                "header": "Bearer abc.def",
                "message": "password=hunter2",
                "tokens": 42,
            },
        )
    )

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["data"] == {
        "api_key": "[REDACTED]",
        "header": "Bearer [REDACTED]",
        "message": "password=[REDACTED]",
        "tokens": 42,
    }


@pytest.mark.asyncio
async def test_scripted_model_keeps_declared_usage_when_constructed_directly() -> None:
    response = ModelResponse(content="done", usage=TokenUsage(10, 5))
    model = ScriptedModel([response])

    completed = await model.complete(ModelRequest((Message(Role.USER, "a much longer prompt"),)))

    assert completed.usage == TokenUsage(10, 5)


@pytest.mark.asyncio
async def test_script_file_measures_context_tokens_when_input_tokens_is_omitted(
    tmp_path: Path,
) -> None:
    script = tmp_path / "responses.json"
    script.write_text(
        json.dumps(
            [
                {"content": "", "tool_calls": [], "output_tokens": 4},
                {"content": "done", "output_tokens": 2},
            ]
        ),
        encoding="utf-8",
    )
    model = ScriptedModel.from_file(script)
    short = ModelRequest((Message(Role.USER, "hi"),))
    long = ModelRequest((Message(Role.USER, "x" * 4_000),))

    first = await model.complete(short)
    second = await model.complete(long)

    assert first.usage.output_tokens == 4
    assert second.usage.output_tokens == 2
    assert first.usage.input_tokens == 1
    assert second.usage.input_tokens == 1_000


@pytest.mark.asyncio
async def test_script_file_honours_an_explicit_input_token_count(tmp_path: Path) -> None:
    script = tmp_path / "responses.json"
    script.write_text(
        json.dumps([{"content": "done", "input_tokens": 7, "output_tokens": 1}]),
        encoding="utf-8",
    )
    model = ScriptedModel.from_file(script)

    completed = await model.complete(ModelRequest((Message(Role.USER, "x" * 4_000),)))

    assert completed.usage == TokenUsage(7, 1)


@pytest.mark.asyncio
async def test_trace_writer_can_own_the_lifetime_of_its_file(tmp_path: Path) -> None:
    path = tmp_path / "traces" / "run.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text('{"stale": true}\n', encoding="utf-8")

    writer = JsonlTraceWriter(path, truncate_on_start=True)
    await writer.append(Event("run_started", "r1", 0, {"task_length": 3}))
    await writer.append(Event("run_finished", "r1", 1, {"status": "finished"}))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "stale" not in path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_trace_writer_appends_by_default(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    writer = JsonlTraceWriter(path)

    await writer.append(Event("run_started", "r1", 0))
    await writer.append(Event("run_finished", "r1", 1))

    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


@pytest.mark.asyncio
async def test_credential_redactor_sanitizes_provider_output_before_loop() -> None:
    secret = "synthetic_gui_secret"
    model = CredentialRedactingModel(
        ScriptedModel(
            [
                ModelResponse(
                    content=secret,
                    reasoning_content=secret,
                    finish_reason=secret,
                    tool_calls=(ToolCall(secret, secret, {secret: [secret, {"nested": secret}]}),),
                )
            ]
        ),
        secret,
    )
    response = await model.complete(ModelRequest(()))
    assert secret not in str(response)
    assert response.content == "[REDACTED]"
    assert response.tool_calls[0].arguments == {
        "[REDACTED]": ["[REDACTED]", {"nested": "[REDACTED]"}]
    }


@pytest.mark.asyncio
async def test_credential_redactor_keeps_safe_error_classification() -> None:
    secret = "synthetic_gui_secret"

    class FailingModel:
        async def complete(self, request: ModelRequest) -> ModelResponse:
            del request
            raise ModelAdapterError(
                secret, code="rate_limited", retryable=True, usage=TokenUsage(10, 5, 0.0, 4)
            )

    model = CredentialRedactingModel(FailingModel(), secret)
    with pytest.raises(ModelAdapterError, match=r"\[REDACTED\]") as error:
        await model.complete(ModelRequest(()))
    assert error.value.code == "rate_limited"
    assert error.value.retryable
    assert error.value.usage == TokenUsage(10, 5, 0.0, 4)


@pytest.mark.asyncio
async def test_wrapped_non_stream_failure_preserves_a_partial_subtotal() -> None:
    class Partial:
        async def complete(self, request: ModelRequest) -> ModelResponse:
            del request
            raise ModelAdapterError(
                "upstream failure", code="server_error", usage=TokenUsage(7, 3), usage_known=False
            )

    with pytest.raises(ModelAdapterError) as caught:
        await CredentialRedactingModel(Partial(), "secret").complete(ModelRequest(()))
    assert caught.value.usage == TokenUsage(7, 3)
    assert not caught.value.usage_known


@pytest.mark.asyncio
@pytest.mark.parametrize("require_usage", [False, True])
async def test_retry_without_a_usage_receipt_keeps_the_subtotal_and_the_gap(
    monkeypatch: pytest.MonkeyPatch, *, require_usage: bool
) -> None:
    attempts = []

    def send(request: object, *, timeout: float) -> io.BytesIO:
        del request, timeout
        attempts.append("sent")
        if len(attempts) == 1:
            raise TimeoutError
        return io.BytesIO(
            json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 4,
                        "prompt_cache_hit_tokens": 3,
                    },
                }
            ).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", send)
    model = CredentialRedactingModel(
        OpenAICompatibleModel(
            endpoint="https://service.invalid",
            model="test",
            backoff_seconds=0,
            require_usage=require_usage,
        ),
        "opaque",
    )
    if require_usage:
        with pytest.raises(ModelAdapterError) as error:
            await model.complete(ModelRequest(()))
        assert error.value.code == "missing_usage"
        assert error.value.usage == TokenUsage(10, 4, cached_input_tokens=3)
        assert not error.value.usage_known
    else:
        response = await model.complete(ModelRequest(()))
        assert response.content == "ok"
        assert response.usage == TokenUsage(10, 4, cached_input_tokens=3)
        assert not response.usage_known
    assert len(attempts) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("oversize", [False, True])
async def test_http_error_masks_echoed_credential_before_clipping(
    monkeypatch: pytest.MonkeyPatch, *, oversize: bool
) -> None:
    secret = "synthetic_sensitive_marker"

    def send(request: object, *, timeout: float) -> io.BytesIO:
        del request, timeout
        body = ("reason " + "x" * 382 + secret + " tail").encode()
        if oversize:
            body += b"x" * 65_536
        raise urllib.error.HTTPError(
            "https://service.invalid", 400, "test", Headers(), io.BytesIO(body)
        )

    monkeypatch.setattr("urllib.request.urlopen", send)
    adapter = OpenAICompatibleModel(
        endpoint="https://service.invalid", model="test", api_key=secret
    )
    with pytest.raises(ModelAdapterError) as caught:
        await CredentialRedactingModel(adapter, secret).complete(ModelRequest(()))
    assert "synthetic" not in str(caught.value)
    if oversize:
        assert "exceeded size limit" in str(caught.value)
        assert "reason " not in str(caught.value)
    else:
        assert "reason " in str(caught.value)
        assert "[REDACTED]" in str(caught.value)
