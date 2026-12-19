"""Offline OpenAI-compatible streaming and terminal regression tests."""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

import httpx
import pytest

from myagentrun.adapters import JsonlTraceWriter, ModelAdapterError, OpenAICompatibleModel
from myagentrun.adapters.models import CredentialRedactingModel
from myagentrun.adapters.streaming import IncrementalRedactor
from myagentrun.composition import RuntimeOptions, build_local_runtime
from myagentrun.domain import Event, FailureCategory, ModelRequest, RunStatus, TokenUsage
from myagentrun.evaluation import TraceRun, build_replay, classify_failure
from myagentrun.evaluation.replay import to_markdown as render_replay
from myagentrun.runtime import EventBus
from myagentrun.turn_display import TurnDisplay

_REPORTED = {"prompt_tokens": 6, "completion_tokens": 2, "prompt_cache_hit_tokens": 3}
_USAGE = TokenUsage(6, 2, cached_input_tokens=3)
_PARTIAL = "discarded words " * 30


@pytest.mark.parametrize(
    "fragment",
    [
        'password = "' + ("repeated " * 25) + 'sensitive_tail"',
        "Authorization: Basic " + ("ab " * 50) + "sensitive_tail",
        '{"api_key": "' + ("long " * 40) + 'sensitive_tail"}',
        "provider " + ("private " * 20) + "sensitive_tail",
    ],
)
def test_incremental_output_matches_whole_redaction_across_long_secrets(fragment: str) -> None:
    sanitizer = IncrementalRedactor("provider " + ("private " * 20) + "sensitive_tail")
    prefix = sanitizer.feed("safe context " * 30)
    assert prefix
    chunks = [sanitizer.feed(character) for character in fragment + "\nresumed " + "ok " * 50]
    rendered = prefix + "".join(chunks) + sanitizer.feed("", final=True)
    assert "sensitive_tail" not in rendered
    assert "private " not in rendered
    assert "[REDACTED]" in rendered
    assert "resumed " in rendered


def _sse(
    text: str,
    *,
    finish: str | None = "stop",
    done: bool = True,
    reported: bool = True,
) -> str:
    chunk = {"choices": [{"delta": {"content": text}, "finish_reason": finish}]}
    frames = [json.dumps(chunk)]
    if reported:
        frames.append(json.dumps({"choices": [], "usage": _REPORTED}))
    if done:
        frames.append("[DONE]")
    return "".join(f"data: {frame}\n\n" for frame in frames)


class _BrokenStream(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _sse("hidden", done=False).encode()
        raise httpx.RemoteProtocolError("peer disconnected")

    async def aclose(self) -> None:
        self.closed = True

    closed = False


class _WaitingStream(httpx.AsyncByteStream):
    def __init__(self, ready: asyncio.Event, *, reported: bool) -> None:
        self.ready = ready
        self.reported = reported

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _sse("hidden", done=False, reported=self.reported).encode()
        self.ready.set()
        await asyncio.Event().wait()


def _model(
    *attempts: str | int | httpx.AsyncByteStream,
    sleep: Callable[[float], Awaitable[None]] | None = None,
    max_attempts: int = 3,
    require_usage: bool = False,
) -> tuple[OpenAICompatibleModel, list[httpx.Request], list[float]]:
    requests: list[httpx.Request] = []
    delays: list[float] = []

    def respond(request: httpx.Request) -> httpx.Response:
        attempt = attempts[len(requests)]
        requests.append(request)
        if isinstance(attempt, int):
            return httpx.Response(attempt)
        if isinstance(attempt, str):
            return httpx.Response(200, text=attempt)
        return httpx.Response(200, stream=attempt)

    async def record(delay: float) -> None:
        delays.append(delay)
        if sleep is not None:
            await sleep(delay)

    model = OpenAICompatibleModel(
        endpoint="https://provider.invalid/v1/chat/completions",
        model="test-model",
        api_key="test-secret",
        max_attempts=max_attempts,
        backoff_seconds=0.25,
        max_backoff_seconds=0.3,
        sleep=record,
        transport=httpx.MockTransport(respond),
        require_usage=require_usage,
    )
    return model, requests, delays


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["no_finish", "no_done", "disconnect"])
async def test_stream_retries_without_leaking_failed_text(failure: str) -> None:
    broken = _BrokenStream()
    failures: dict[str, str | httpx.AsyncByteStream] = {
        "no_finish": _sse("hidden", finish=None),
        "no_done": _sse("hidden", done=False),
        "disconnect": broken,
    }
    model, requests, delays = _model(failures[failure], _sse("final answer"))

    events = [event async for event in model.stream(ModelRequest(()))]

    assert len(requests) == 2
    assert delays == [0.25]
    assert "".join(event.text for event in events) == "final answer"
    response = events[-1].response
    assert response is not None
    assert response.content == "final answer"
    assert response.usage == _USAGE + _USAGE
    assert response.usage_known
    if failure == "disconnect":
        assert broken.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("reports", [(True, True, True), (True, False, False), (False,) * 3])
async def test_stream_exhaustion_preserves_reported_usage(reports: tuple[bool, ...]) -> None:
    model, requests, delays = _model(
        *(_sse("hidden", finish=None, reported=reported) for reported in reports)
    )
    wrapped = CredentialRedactingModel(model, "test-secret")

    with pytest.raises(ModelAdapterError) as caught:
        await anext(wrapped.stream(ModelRequest(())))

    assert len(requests) == 3
    assert delays == [0.25, 0.3]
    assert caught.value.code == "stream_incomplete"
    expected = {0: None, 1: _USAGE, 3: _USAGE + _USAGE + _USAGE}
    assert caught.value.usage == expected[sum(reports)]
    assert caught.value.usage_known is all(reports)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "code"), [(400, "client_error"), (401, "auth_error"), (403, "auth_error")]
)
async def test_stream_does_not_retry_rejected_requests(status: int, code: str) -> None:
    model, requests, delays = _model(status)

    with pytest.raises(ModelAdapterError) as caught:
        await anext(model.stream(ModelRequest(())))

    assert caught.value.code == code
    assert len(requests) == 1
    assert not delays


@pytest.mark.asyncio
async def test_stream_require_usage_preserves_known_subtotal_on_error() -> None:
    model, _, _ = _model(
        _sse("hidden", finish=None, reported=False), _sse("final answer"), require_usage=True
    )

    with pytest.raises(ModelAdapterError) as caught:
        _ = [event async for event in model.stream(ModelRequest(()))]

    assert caught.value.code == "missing_usage"
    assert caught.value.usage == _USAGE
    assert not caught.value.usage_known


@pytest.mark.asyncio
@pytest.mark.e2e
@pytest.mark.parametrize("visible_partial", [False, True])
async def test_stream_retry_boundary_in_turn_display(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], *, visible_partial: bool
) -> None:
    first = _sse(_PARTIAL if visible_partial else "hidden", finish=None, reported=visible_partial)
    model, requests, delays = _model(first, _sse("final answer"))
    display = TurnDisplay()
    display.begin("turn")
    bus = EventBus()
    bus.subscribe("*", display.on_event)
    trace_path = tmp_path / "turn.jsonl"
    bus.subscribe("*", JsonlTraceWriter(trace_path))
    calls: list[Event] = []

    async def record(event: Event) -> None:
        calls.append(event)

    bus.subscribe("model_call_completed", record)
    bus.subscribe("model_call_failed", record)
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=CredentialRedactingModel(model, "test-secret"),
        options=RuntimeOptions(streaming_enabled=True),
        events=bus,
    )
    try:
        result = await runtime.agent.run("test streaming", run_id="turn")
        display.show_result(result, cost_reportable=False, show_verification=False)
    finally:
        assert runtime.close is not None
        await runtime.close()
    output = capsys.readouterr().out

    assert result.unknown_usage_calls == int(not visible_partial)
    assert result.token_usage == _USAGE
    replay = build_replay(TraceRun.from_file(trace_path))
    assert replay.tokens == (6, 2, 3)
    assert replay.to_json()["token_usage_complete"] is visible_partial
    assert replay.to_json()["unknown_usage_calls"] == result.unknown_usage_calls
    assert ("known subtotal" in render_replay(replay)) is (not visible_partial)
    assert len(calls) == 1
    assert calls[0].data["usage_known"] is visible_partial
    assert calls[0].data["input_tokens"] == _USAGE.input_tokens
    if visible_partial:
        assert result.status is RunStatus.FAILED
        assert result.answer == ""
        assert "discarded words" in output
        assert "\n  Model response interrupted.\n" in output
        assert "final answer" not in output
        assert len(requests) == 1
        assert not delays
    else:
        assert result.status is RunStatus.FINISHED
        assert result.answer == "final answer"
        assert "8 tokens (incomplete usage)" in output
        assert output.count("assistant > final answer") == 1
        assert "hidden" not in output
        assert len(requests) == 2
        assert delays == [0.25]


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_reports_usage", [None, False, True])
async def test_cancel_during_stream_retry_preserves_reported_usage(
    tmp_path: Path, *, retry_reports_usage: bool | None
) -> None:
    ready = asyncio.Event()
    first = _sse("hidden", finish=None)

    async def pause(_delay: float) -> None:
        ready.set()
        await asyncio.Event().wait()

    if retry_reports_usage is None:
        model, requests, _ = _model(first, sleep=pause)
    else:
        model, requests, _ = _model(first, _WaitingStream(ready, reported=retry_reports_usage))
    bus = EventBus()
    failures: list[Event] = []

    async def record(event: Event) -> None:
        failures.append(event)

    bus.subscribe("model_call_failed", record)
    runtime = build_local_runtime(
        workspace=tmp_path, model=model, options=RuntimeOptions(streaming_enabled=True), events=bus
    )
    task = asyncio.create_task(runtime.agent.run("cancel streaming"))
    try:
        async with asyncio.timeout(2):
            await ready.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert runtime.close is not None
        await runtime.close()
    assert len(requests) == (1 if retry_reports_usage is None else 2)
    assert len(failures) == 1
    expected = _USAGE + _USAGE if retry_reports_usage else _USAGE
    assert failures[0].data["input_tokens"] == expected.input_tokens
    assert failures[0].data["usage_known"] is (retry_reports_usage is not False)


@pytest.mark.asyncio
@pytest.mark.e2e
async def test_invalid_frame_is_a_protocol_failure_with_independent_usage_and_safe_trace(
    tmp_path: Path,
) -> None:
    body = json.dumps(
        {"choices": [{"delta": {"content": {"private": "marker_do_not_log"}}}], "usage": _REPORTED}
    )
    model, requests, delays = _model(f"data: {body}\n\ndata: [DONE]\n\n")
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=CredentialRedactingModel(model, "test-secret"),
        options=RuntimeOptions(streaming_enabled=True),
    )
    path = tmp_path / "events.jsonl"
    runtime.events.subscribe("*", JsonlTraceWriter(path))
    try:
        result = await runtime.agent.run("handle broken provider", run_id="bad_frame")
    finally:
        if runtime.close is not None:
            await runtime.close()
    assert result.status is RunStatus.FAILED
    assert len(requests) == 1
    assert not delays
    assert result.tool_calls == 0
    assert result.token_usage == _USAGE
    assert result.unknown_usage_calls == 0
    assert "marker_do_not_log" not in path.read_text()
    trace = TraceRun.from_file(path)
    [failure] = trace.by_name("model_call_failed")
    assert failure.data["code"] == "invalid_stream_frame"
    assert failure.data["retryable"] is False
    assert "choices" in str(failure.data["error"])
    assert build_replay(trace).tokens == (6, 2, 3)
    assert (
        classify_failure(status="failed", verified=None, trace=trace).category
        is FailureCategory.PROVIDER_ERROR
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        "not-json",
        json.dumps({"error": {"message": "private_marker"}}),
        json.dumps({"choices": "private_marker"}),
    ],
)
async def test_invalid_or_error_frame_cannot_certify_an_earlier_finish(payload: str) -> None:
    model, requests, delays = _model(
        _sse("candidate", done=False, reported=False) + f"data: {payload}\n\ndata: [DONE]\n\n"
    )
    with pytest.raises(ModelAdapterError) as caught:
        _ = [event async for event in model.stream(ModelRequest(()))]
    assert caught.value.code == "invalid_stream_frame"
    assert not caught.value.usage_known
    assert not caught.value.retryable
    assert "private_marker" not in str(caught.value)
    assert len(requests) == 1
    assert not delays


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": True, "completion_tokens": 2},
        {"prompt_tokens": 2, "completion_tokens": "3"},
        {"prompt_tokens": 2, "completion_tokens": 3, "prompt_cache_hit_tokens": 4},
        {
            "prompt_tokens": 2,
            "completion_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": -1},
        },
    ],
)
async def test_stream_does_not_invent_usage_from_invalid_fields(usage: dict[str, object]) -> None:
    frame = json.dumps({"choices": [], "usage": usage})
    model, _, _ = _model(
        _sse("ok", done=False, reported=False) + f"data: {frame}\n\ndata: [DONE]\n\n"
    )
    with pytest.raises(ModelAdapterError) as caught:
        _ = [event async for event in model.stream(ModelRequest(()))]
    assert caught.value.code == "invalid_stream_frame"
    assert caught.value.usage is None
    assert not caught.value.usage_known


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 503])
async def test_stream_transient_http_status_retries_but_does_not_invent_complete_usage(
    status: int,
) -> None:
    model, requests, delays = _model(status, _sse("recovered"))
    events = [event async for event in model.stream(ModelRequest(()))]
    assert len(requests) == 2
    assert delays == [0.25]
    response = events[-1].response
    assert response is not None
    assert response.content == "recovered"
    assert response.usage == _USAGE
    assert not response.usage_known


@pytest.mark.asyncio
async def test_partial_tool_call_before_disconnect_is_neither_retried_nor_executed(
    tmp_path: Path,
) -> None:
    function = {
        "name": "write_file",
        "arguments": json.dumps({"path": "unexpected", "content": "x"}),
    }
    delta = {"tool_calls": [{"index": 0, "id": "c", "function": function}]}
    payload = json.dumps({"choices": [{"delta": delta}]})
    model, requests, delays = _model(f"data: {payload}\n\n", _sse("unwanted replay"))
    runtime = build_local_runtime(
        workspace=tmp_path,
        model=model,
        options=RuntimeOptions(streaming_enabled=True, allow_write=True),
    )
    try:
        result = await runtime.agent.run("stream tool")
    finally:
        if runtime.close is not None:
            await runtime.close()
    assert result.status is RunStatus.FAILED
    assert len(requests) == 1
    assert not delays
    assert result.tool_calls == 0
    assert not (tmp_path / "unexpected").exists()


@pytest.mark.asyncio
async def test_invalid_tool_json_remains_an_action_error() -> None:
    delta = {
        "tool_calls": [{"index": 0, "id": "c", "function": {"name": "read_file", "arguments": "["}}]
    }
    frame = json.dumps(
        {"choices": [{"delta": delta, "finish_reason": "tool_calls"}], "usage": _REPORTED}
    )
    model, requests, _ = _model(f"data: {frame}\n\ndata: [DONE]\n\n")
    with pytest.raises(ModelAdapterError) as caught:
        await anext(model.stream(ModelRequest(())))
    assert caught.value.code == "invalid_tool_arguments"
    assert caught.value.usage == _USAGE
    assert len(requests) == 1
