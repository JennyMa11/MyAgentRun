"""Progressive Memory runtime settings, startup and actual Loop integration."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from memory_progressive_support import (
    _assert_database_unchanged,
    _commit_fixture,
    _configuration,
    _reference,
    _runtime,
    _setup,
)
from myagentrun.adapters import ScriptedModel
from myagentrun.adapters.memory import SQLiteMemoryStore
from myagentrun.adapters.trace import JsonlTraceWriter
from myagentrun.composition import RuntimeOptions, build_local_runtime
from myagentrun.config import ConfigError, resolve_config
from myagentrun.configured_runtime import build_configured_runtime
from myagentrun.domain import (
    AgentBudget,
    ErrorInfo,
    JsonValue,
    Message,
    ModelRequest,
    ModelResponse,
    Role,
    RunStatus,
    TokenUsage,
    ToolCall,
    ToolObservation,
    ToolStatus,
)
from myagentrun.domain.memory import (
    MemoryConfig,
    MemoryEntry,
    MemoryEvidenceFile,
    MemoryEvidenceGrant,
    MemoryKind,
)

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_mv2_01_common_fixture_first_request_has_all_three_body_free_cards(
    tmp_path: Path,
) -> None:
    _, store, private, sqlite_entry = await _setup(tmp_path)
    entries = [sqlite_entry]
    for entry_id, topic, body, paths, error in (
        ("a_env", "env_rule", "Use uv for project commands.", (), None),
        (
            "c_value",
            "value_error",
            "Validate the empty input first.",
            ("src/parse.py",),
            "ValueError",
        ),
    ):
        entries.append(
            await _commit_fixture(
                store,
                private,
                MemoryEntry.propose(
                    entry_id,
                    "alpha",
                    MemoryKind.ENVIRONMENT,
                    topic=topic,
                    content=body,
                    source_run_id="source_one",
                    applicable_version="v1",
                    paths=paths,
                    error_type=error,
                ),
            )
        )
    await store.close()
    before = (private / "memory.sqlite3").read_bytes()
    model = ScriptedModel([ModelResponse("done")])
    runtime = build_local_runtime(
        workspace=tmp_path / "workspace",
        model=model,
        options=RuntimeOptions(
            memory=_configuration(private), enabled_tools=frozenset({"read_file"})
        ),
        budget=AgentBudget(
            max_steps=12, max_tokens=8000, max_tool_calls=16, max_duration_seconds=30
        ),
    )
    try:
        result = await runtime.agent.run("Start a new task.", run_id="common-fixture")
        assert result.status is RunStatus.FINISHED
        message = next(m for m in model.requests[0].messages if m.name == "project_memory_index")
        cards = json.loads(message.content)["cards"]
        assert [card["entry_id"] for card in cards] == ["a_env", "b_sqlite", "c_value"]
        assert [card["applicability"] for card in cards] == [
            "unconditional",
            "conditional",
            "conditional",
        ]
        assert [card["paths"] for card in cards] == [[], ["src/db"], ["src/parse.py"]]
        assert [card["error_type"] for card in cards] == [None, None, "ValueError"]
        assert all(entry.content not in str(model.requests) for entry in entries)
        assert str(private) not in str(model.requests)
        _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
        (tmp_path / "memory_requests.json").write_text(
            json.dumps([asdict(r) for r in model.requests])
        )
    finally:
        if runtime.close is not None:
            await runtime.close()


@pytest.mark.asyncio
async def test_executed_hidden_reads_are_not_forgotten_when_main_history_has_no_tool_round(
    tmp_path: Path,
) -> None:
    reader, store, _, entry = await _setup(tmp_path)
    reader.begin_run("actor")
    try:
        reader.observe(
            ToolObservation(
                "hidden_read",
                "read_file",
                ToolStatus.SUCCEEDED,
                effective_call=ToolCall("hidden_read", "read_file", {"path": "src/db/a.py"}),
            )
        )
        reader.observe_history(())
        observed = await _runtime(reader).execute(
            ToolCall("read", "read_memory", {"references": [_reference(entry)]}), "actor", 2
        )
        assert entry.content in str(observed.result)
    finally:
        reader.end_run("actor")
        await store.close()


def test_progressive_config_is_explicit_and_limits_only_decrease(tmp_path: Path) -> None:
    settings: dict[str, JsonValue] = {
        "project_id": "alpha",
        "applicable_version": "v1",
        "database": str(tmp_path / "private" / "memory.sqlite3"),
        "storage_root": str(tmp_path / "private"),
        "retrieval_mode": "progressive_v2",
        "index_token_limit": 400,
    }
    config = resolve_config(cli={"memory": settings}, environ={}).options.memory
    assert config is not None
    assert config.retrieval_mode == "progressive_v2"
    assert config.index_token_limit == 400
    assert not (tmp_path / "private").exists()
    with pytest.raises(ConfigError):
        resolve_config(cli={"memory": {**settings, "index_token_limit": 513}}, environ={})


@pytest.mark.parametrize("route", ["local", "configured"])
@pytest.mark.asyncio
async def test_mv2_19_disabled_does_no_memory_io_and_default_v1_matches_explicit_v1(
    tmp_path: Path, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, store, private, _ = await _setup(tmp_path)
    await store.close()
    config = _configuration(private)
    default_v1 = MemoryConfig(
        config.project_id,
        config.applicable_version,
        config.database,
        config.storage_root,
        evidence_root=config.evidence_root,
        evidence_grants=config.evidence_grants,
    )
    requests: list[list[ModelRequest]] = []

    def forbidden_store(*args: object, **kwargs: object) -> SQLiteMemoryStore:
        del args, kwargs
        raise AssertionError("disabled Memory must not initialize private storage")

    for variant, memory in enumerate(
        (None, default_v1, replace(default_v1, retrieval_mode="deterministic_v1"))
    ):
        monkeypatch.setattr(
            "myagentrun.runtime.memory_mount.SQLiteMemoryStore",
            forbidden_store if memory is None else SQLiteMemoryStore,
        )
        model = ScriptedModel([ModelResponse("done", usage=TokenUsage(2, 1)) for _ in range(2)])
        build = build_local_runtime if route == "local" else build_configured_runtime
        runtime = build(
            workspace=tmp_path / "workspace",
            model=model,
            options=RuntimeOptions(memory=memory, enabled_tools=frozenset({"read_file"})),
            budget=AgentBudget(
                max_steps=12, max_tokens=8000, max_tool_calls=16, max_duration_seconds=30
            ),
        )
        before = (private / "memory.sqlite3").read_bytes()
        try:
            for run_id in ("first", "second"):
                result = await runtime.agent.run(
                    "Start a fresh task.", run_id=f"variant_{variant}_{run_id}"
                )
                assert result.status is RunStatus.FINISHED
                assert result.tool_calls == (0 if memory is None else 1)
                assert result.token_usage == TokenUsage(2, 1)
            assert all({tool.name for tool in r.tools} == {"read_file"} for r in model.requests)
            assert not any(
                m.name in {"project_memory", "project_memory_index"}
                for r in model.requests
                for m in r.messages
            )
            _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
            requests.append(model.requests)
        finally:
            if runtime.close is not None:
                await runtime.close()
    assert requests[1] == requests[2]
    assert requests[0] == requests[1]
    (tmp_path / "memory_requests.json").write_text(
        json.dumps([[asdict(r) for r in group] for group in requests])
    )


@pytest.mark.parametrize("route", ["local", "configured"])
@pytest.mark.parametrize(
    "strategy", ["full", "sliding", "summary", "retrieval", "retrieval_summary", "symbol", "budget"]
)
@pytest.mark.asyncio
async def test_mv2_01_03_19_actual_loop_indexes_then_reads_without_future_call_authority(
    tmp_path: Path,
    route: str,
    strategy: str,
) -> None:
    _, store, private, entry = await _setup(tmp_path)
    workspace = tmp_path / "workspace"
    (workspace / "src" / "db").mkdir(parents=True)
    (workspace / "src" / "db" / "a.py").write_text("x = 1\n")
    grant = MemoryEvidenceGrant(
        "configuration",
        MemoryEvidenceFile(
            "bundle.json", hashlib.sha256((private / "bundle.json").read_bytes()).hexdigest()
        ),
    )
    await store.close()
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall("early", "read_memory", {"references": [_reference(entry)]}),
                    ToolCall("file", "read_file", {"path": "src/db/a.py"}),
                )
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall("search", "search_memory", {"query": "sqlite"}),
                    ToolCall("read", "read_memory", {"references": [_reference(entry)]}),
                )
            ),
            ModelResponse("done"),
        ]
    )
    options = RuntimeOptions(
        memory=MemoryConfig(
            "alpha",
            "v1",
            str(private / "memory.sqlite3"),
            str(private),
            evidence_root=str(private),
            evidence_grants=(grant,),
            retrieval_mode="progressive_v2",
        ),
        enabled_tools=frozenset({"read_file", "search_memory", "read_memory"}),
        context_strategy=strategy,
    )
    budget = AgentBudget(max_steps=12, max_tokens=8000, max_tool_calls=16, max_duration_seconds=30)
    runtime = (
        build_local_runtime(workspace=workspace, model=model, options=options, budget=budget)
        if route == "local"
        else build_configured_runtime(
            workspace=workspace, model=model, options=options, budget=budget
        )
    )
    trace = tmp_path / "trace.jsonl"
    unsubscribe = runtime.events.subscribe("*", JsonlTraceWriter(trace))
    try:
        result = await runtime.agent.run("Inspect the SQLite module.", run_id="actor")
        assert result.status is RunStatus.FINISHED
        assert result.tool_calls >= 7
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        assert sum(row["name"] == "memory_index_prepared" for row in rows) == 3
        assert any(
            row["name"] == "memory_read_completed" and row["data"]["call_id"] == "read"
            for row in rows
        )
        events = [row for row in rows if row["name"].startswith("memory_")]
        assert all(entry.content not in str(row["data"]) for row in events)
        assert any(message.name == "project_memory_index" for message in model.requests[0].messages)
        assert entry.content not in str(model.requests[0].messages)
        early = next(m for m in result.history if m.tool_call_id == "early")
        # Repository retrieval may genuinely read the file before the first model call.
        # Check actual causal facts, not whether a strategy happens to perform retrieval.
        earlier = rows[
            : next(
                i
                for i, row in enumerate(rows)
                if row["name"] == "tool_call_completed" and row["data"]["call_id"] == "early"
            )
        ]
        prior_reads = {
            row["data"]["call_id"]
            for row in earlier
            if row["name"] == "tool_call_started"
            and row["data"]["tool"] == "read_file"
            and row["data"]["arguments"].get("path") == "src/db/a.py"
        }
        accessed = any(
            row["name"] == "tool_call_completed"
            and row["data"]["call_id"] in prior_reads
            and row["data"]["status"] == "succeeded"
            for row in earlier
        )
        assert (entry.content in early.content) is accessed
        if not accessed:
            assert "memory_not_applicable" in early.content
        assert any(
            message.name == "project_memory" and entry.content in message.content
            for message in model.requests[-1].messages
        )
        tools = {tool.name for tool in model.requests[0].tools}
        assert tools == {"read_file", "search_memory", "read_memory"}
        model.responses.append(ModelResponse("Fresh run."))
        second = await runtime.agent.run("Start a separate task.", run_id="second")
        assert second.status is RunStatus.FINISHED
        assert entry.content not in str(model.requests[-1].messages)
        assert runtime.conversations is not None
        model.responses.extend(
            [
                ModelResponse(
                    tool_calls=(
                        ToolCall("recall", "read_memory", {"references": [_reference(entry)]}),
                    )
                ),
                ModelResponse("Conversation recalled."),
            ]
        )
        request_count = len(model.requests)
        conversation = await runtime.conversations.run_turn(
            "Continue the recorded task.",
            run_id="conversation",
            seed=result.history,
        )
        assert conversation.status is RunStatus.FINISHED
        assert entry.content not in str(model.requests[request_count].messages)
        assert entry.content in str(model.requests[-1].messages)
        (tmp_path / "memory_requests.json").write_text(
            json.dumps([asdict(request) for request in model.requests], ensure_ascii=False) + "\n"
        )
    finally:
        unsubscribe()
        if runtime.close is not None:
            await runtime.close()


@pytest.mark.parametrize("reuse_id", [False, True])
@pytest.mark.asyncio
async def test_mv2_04_error_recovery_withdraws_body_from_the_derived_request(
    tmp_path: Path,
    *,
    reuse_id: bool,
) -> None:
    reader, store, _, entry = await _setup(tmp_path, error_type="ValueError")
    reader.begin_run("actor")
    runtime = _runtime(reader)
    try:
        # The applicable path must come from a real successful read; the failure
        # below only establishes the error fact this test withdraws on recovery.
        reader.observe(
            ToolObservation(
                "visit",
                "read_file",
                ToolStatus.SUCCEEDED,
                effective_call=ToolCall("visit", "read_file", {"path": "src/db/a.py"}),
            )
        )
        reader.observe(
            ToolObservation(
                "bad",
                "read_file",
                ToolStatus.FAILED,
                error=ErrorInfo("ValueError", "Invalid input"),
                effective_call=ToolCall("bad", "read_file", {"path": "src/db/a.py"}),
            )
        )
        call = ToolCall("read", "read_memory", {"references": [_reference(entry)]})
        result = await runtime.execute(call, "actor", 1)
        assert entry.content in str(result.result)
        factual: tuple[Message, ...] = (
            Message(Role.ASSISTANT, "", tool_calls=(call,)),
            Message(
                Role.TOOL,
                json.dumps({"result": result.result}),
                tool_call_id="read",
                name="read_memory",
            ),
        )
        if reuse_id:
            factual = (
                *factual,
                Message(
                    Role.ASSISTANT,
                    "",
                    tool_calls=(ToolCall("read", "search_memory", {"query": "sqlite"}),),
                ),
                Message(
                    Role.TOOL, '{"result":{"cards":[]}}', tool_call_id="read", name="search_memory"
                ),
            )
        reader.observe(
            ToolObservation(
                "good",
                "read_file",
                ToolStatus.SUCCEEDED,
                effective_call=ToolCall("good", "read_file", {"path": "src/db/a.py"}),
            )
        )
        await runtime.execute(ToolCall("prepare", "prepare_memory_index", {}), "actor", 2)
        derived = reader.sanitize_request(ModelRequest(messages=factual, tools=()))
        assert entry.content not in str(derived.messages)
        assert entry.content in factual[1].content
        assert derived.messages[-1].tool_call_id == "read"
        assert reader.selection_for("actor").entries == ()
    finally:
        reader.end_run("actor")
        await store.close()
