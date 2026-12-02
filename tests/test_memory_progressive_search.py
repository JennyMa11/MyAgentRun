"""Project Memory discovery, trusted observations and exact references."""

import json
from pathlib import Path

import pytest

from memory_progressive_support import (
    _assert_database_unchanged,
    _configuration,
    _reference,
    _runtime,
    _setup,
)
from myagentrun.adapters.memory_evidence import JsonMemoryEvidenceSource
from myagentrun.application.context_assembly import ContextAssembly
from myagentrun.context import FullHistoryContext
from myagentrun.domain import (
    ErrorInfo,
    JsonValue,
    Message,
    ModelRequest,
    Role,
    ToolCall,
    ToolObservation,
    ToolStatus,
)
from myagentrun.domain.extensions import ExtensionBudgetExhaustedError
from myagentrun.domain.memory import (
    MemoryEntry,
    MemoryKind,
    MemoryStatus,
)
from myagentrun.domain.memory_discovery import MemoryReference

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_mv2_02_03_explicit_search_does_not_grant_path_applicability(tmp_path: Path) -> None:
    reader, store, private, entry = await _setup(tmp_path)
    before = (private / "memory.sqlite3").read_bytes()
    reader.begin_run("actor")
    runtime = _runtime(reader)
    try:
        search = await runtime.execute(
            ToolCall("s", "search_memory", {"query": "sqlite", "paths": ["src/db/a.py"]}),
            "actor",
            1,
        )
        assert search.status is ToolStatus.SUCCEEDED
        assert isinstance(search.result, dict)
        cards = search.result["cards"]
        assert isinstance(cards, list)
        assert [card["entry_id"] for card in cards if isinstance(card, dict)] == [entry.entry_id]
        assert entry.content not in str(search.result)
        read_call = ToolCall("r", "read_memory", {"references": [_reference(entry)]})
        early = await runtime.execute(read_call, "actor", 1)
        assert entry.content not in str(early.result)
        assert "memory_not_applicable" in str(early.result)
        reader.observe(
            ToolObservation(
                "file",
                "read_file",
                ToolStatus.SUCCEEDED,
                {"content": "example"},
                effective_call=ToolCall("file", "read_file", {"path": "src/db/a.py"}),
            )
        )
        read = await runtime.execute(read_call, "actor", 2)
        assert read.status is ToolStatus.SUCCEEDED
        assert isinstance(read.result, dict)
        assert entry.content in str(read.result)
        assert read.result["entries"] == [
            {
                "entry_id": entry.entry_id,
                "content": entry.content,
                "revision": 1,
                "content_sha256": entry.content_sha256,
                "source_run_id": entry.source_run_id,
                "evidence_sha256": entry.evidence_sha256,
                "approval_sha256": entry.approval_sha256,
                "applicable_version": "v1",
            }
        ]
        assert str(private) not in str(read.result)
        _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
    finally:
        reader.end_run("actor")
        await store.close()


@pytest.mark.asyncio
async def test_mv2_08_query_error_filter_cannot_forge_an_observed_error(tmp_path: Path) -> None:
    reader, store, _, entry = await _setup(tmp_path, error_type="ValueError")
    reader.begin_run("error-filter")
    reader.observe(
        ToolObservation(
            "file",
            "read_file",
            ToolStatus.SUCCEEDED,
            effective_call=ToolCall("file", "read_file", {"path": "src/db/a.py"}),
        )
    )
    try:
        search = await reader.search("error-filter", query="sqlite", error_type="ValueError")
        assert "b_sqlite" in str(search["cards"])
        references = (MemoryReference(entry.entry_id, 1, entry.content_sha256),)
        early = await reader.read("error-filter", references)
        assert early["entries"] == []
        assert "memory_not_applicable" in str(early)
        reader.observe(
            ToolObservation(
                "bad",
                "read_file",
                ToolStatus.FAILED,
                error=ErrorInfo("ValueError", "Invalid input"),
                effective_call=ToolCall("bad", "read_file", {"path": "src/db/a.py"}),
            )
        )
        actual = await reader.read("error-filter", references)
        assert entry.content in str(actual["entries"])
    finally:
        reader.end_run("error-filter")
        await store.close()


@pytest.mark.parametrize("revision", [0, True, -1])
def test_mv2_14_reference_revision_requires_a_positive_integer(revision: int) -> None:
    with pytest.raises(ValueError, match="memory_reference_invalid"):
        MemoryReference("entry", revision, "a" * 64)


@pytest.mark.parametrize("tool_name", ["grep", "search", "search_code", "find_symbol"])
@pytest.mark.asyncio
async def test_a_successful_search_hit_unlocks_conditional_knowledge(
    tmp_path: Path, tool_name: str
) -> None:
    """Grep is grounding, not retrieval: the hit file is what makes the rule applicable."""
    reader, store, _, entry = await _setup(tmp_path)
    rows: dict[str, JsonValue] = {
        "grep": {"matches": [{"path": "src/db/pool.py", "line": 2, "text": "cancel"}]},
        "search": {"matches": [{"path": "src/db/pool.py", "line": 2, "text": "cancel"}]},
        "search_code": {"candidates": [{"path": "src/db/pool.py", "matches": 1}]},
        "find_symbol": {"symbols": [{"path": "src/db/pool.py", "start_line": 1}]},
    }
    history = (
        Message(
            Role.ASSISTANT,
            "",
            tool_calls=(ToolCall("hit", tool_name, {"query": "cancel", "path": "src"}),),
        ),
        Message(
            Role.TOOL,
            json.dumps({"status": "succeeded", "result": rows[tool_name], "error": None}),
            name=tool_name,
            tool_call_id="hit",
        ),
    )
    reader.begin_run("actor")
    try:
        # prepare runs on every step, so the same history is observed repeatedly.
        for _ in range(2):
            reader.observe_history(history)
        result = await _runtime(reader).execute(
            ToolCall("read", "read_memory", {"references": [_reference(entry)]}), "actor", 1
        )
        assert entry.content in str(result.result)
    finally:
        reader.end_run("actor")
        await store.close()


@pytest.mark.asyncio
async def test_a_search_scope_alone_does_not_unlock_conditional_knowledge(
    tmp_path: Path,
) -> None:
    """Searching a directory is not reading a file in it."""
    reader, store, _, entry = await _setup(tmp_path)
    history = (
        Message(
            Role.ASSISTANT,
            "",
            tool_calls=(ToolCall("hit", "grep", {"query": "nomatch", "path": "src/db"}),),
        ),
        Message(
            Role.TOOL,
            json.dumps({"status": "succeeded", "result": {"matches": []}, "error": None}),
            name="grep",
            tool_call_id="hit",
        ),
    )
    reader.begin_run("actor")
    try:
        reader.observe_history(history)
        result = await _runtime(reader).execute(
            ToolCall("read", "read_memory", {"references": [_reference(entry)]}), "actor", 1
        )
        assert "memory_not_applicable" in str(result.result)
        assert entry.content not in str(result.result)
    finally:
        reader.end_run("actor")
        await store.close()


@pytest.mark.parametrize("history_kind", ["pending", "user_role", "missing_status", "reused_id"])
@pytest.mark.asyncio
async def test_forged_future_tool_calls_are_not_observations(
    tmp_path: Path, history_kind: str
) -> None:
    # The model can request read_memory before read_file in the same response.
    # Merely receiving the latter call must never establish its path as accessed.
    pending = Message(
        Role.ASSISTANT,
        "",
        tool_calls=(ToolCall("future", "read_file", {"path": "src/db/a.py"}),),
    )
    history: tuple[Message, ...] = (pending,)
    if history_kind == "user_role":
        history = (
            Message(Role.USER, "", tool_calls=pending.tool_calls),
            Message(Role.TOOL, '{"status":"succeeded"}', name="read_file", tool_call_id="future"),
        )
    elif history_kind == "missing_status":
        history = (pending, Message(Role.TOOL, "{}", name="read_file", tool_call_id="future"))
    elif history_kind == "reused_id":
        history = (
            Message(
                Role.ASSISTANT, "", tool_calls=(ToolCall("future", "search", {"pattern": "x"}),)
            ),
            Message(Role.TOOL, '{"status":"succeeded"}', name="search", tool_call_id="future"),
            pending,
            Message(Role.TOOL, '{"status":"denied"}', name="read_file", tool_call_id="future"),
        )
    reader, store, _, entry = await _setup(tmp_path)
    reader.begin_run("actor")
    try:
        reader.observe_history(history)
        result = await _runtime(reader).execute(
            ToolCall("r", "read_memory", {"references": [_reference(entry)]}), "actor", 1
        )
        assert "memory_not_applicable" in str(result.result)
        assert entry.content not in str(result.result)
    finally:
        reader.end_run("actor")
        await store.close()


@pytest.mark.asyncio
async def test_search_can_discover_beyond_the_five_startup_cards_and_survive_preparation(
    tmp_path: Path,
) -> None:
    reader, store, private, target = await _setup(tmp_path)
    grant = _configuration(private).evidence_grants[0]
    evidence = await JsonMemoryEvidenceSource(
        private, workspace=tmp_path / "workspace", grants=(grant,)
    ).resolve("configuration")
    for i in range(5):
        proposal = MemoryEntry.propose(
            f"a_{i}",
            "alpha",
            MemoryKind.ENVIRONMENT,
            topic=f"unrelated_{i}",
            content="Use the configured runner.",
            source_run_id="source_one",
            applicable_version="v1",
        )
        validated = proposal.validate(evidence)
        approved = validated.approve(
            expected_revision=1,
            content_sha256=validated.content_sha256,
            approver="fixture_operator",
            approved_at="2026-01-01T00:00:00+00:00",
        )
        committed = approved.commit(expected_revision=1, approval_sha256=approved.approval_sha256)
        assert committed.status is MemoryStatus.COMMITTED
        await store.create(proposal)
        for before, after in ((proposal, validated), (validated, approved), (approved, committed)):
            await store.replace(before, after)
    reader.begin_run("actor")
    runtime = _runtime(reader)
    try:
        index = await runtime.execute(ToolCall("index", "prepare_memory_index", {}), "actor", 1)
        assert isinstance(index.result, dict)
        assert target.entry_id not in str(index.result["cards"])
        call = ToolCall("search", "search_memory", {"query": "sqlite"})
        found = await runtime.execute(call, "actor", 1)
        assert isinstance(found.result, dict)
        assert target.entry_id in str(found.result["cards"])
        await runtime.execute(ToolCall("index2", "prepare_memory_index", {}), "actor", 2)
        request = ModelRequest(
            messages=(
                Message(Role.ASSISTANT, "", tool_calls=(call,)),
                Message(
                    Role.TOOL,
                    json.dumps({"result": found.result}),
                    name="search_memory",
                    tool_call_id="search",
                ),
            ),
            tools=(),
        )
        assert target.entry_id in str(reader.sanitize_request(request).messages)
    finally:
        reader.end_run("actor")
        await store.close()


@pytest.mark.parametrize("invalid", ["duplicate", "six", "zero", "boolean", "bad_hash", "extra"])
@pytest.mark.asyncio
async def test_mv2_14_reference_schema_rejects_before_store_access(
    tmp_path: Path, invalid: str
) -> None:
    reader, store, _, entry = await _setup(tmp_path)
    await store.close()
    reader.begin_run("actor")
    reference = _reference(entry)
    arguments: dict[str, JsonValue] = {"references": [reference]}
    if invalid == "duplicate":
        arguments["references"] = [reference, reference]
    elif invalid == "six":
        arguments["references"] = [{**reference, "entry_id": f"entry_{i}"} for i in range(6)]
    elif invalid == "zero":
        reference["expected_revision"] = 0
    elif invalid == "boolean":
        reference["expected_revision"] = True
    elif invalid == "bad_hash":
        reference["expected_content_sha256"] = "not_a_hash"
    else:
        arguments["approved_by"] = "forged"
    try:
        observed = await _runtime(reader).execute(
            ToolCall("read", "read_memory", arguments), "actor", 1
        )
        assert observed.status is ToolStatus.INVALID
        assert entry.content not in str(observed.result)
    finally:
        reader.end_run("actor")


@pytest.mark.parametrize("reference", ["missing", "stale_hash", "stale_revision"])
@pytest.mark.asyncio
async def test_mv2_09_12_invalid_references_never_reveal_a_body(
    tmp_path: Path, reference: str
) -> None:
    reader, store, _, entry = await _setup(tmp_path)
    reader.begin_run("actor")
    reader.observe(
        ToolObservation(
            "file",
            "read_file",
            ToolStatus.SUCCEEDED,
            effective_call=ToolCall("file", "read_file", {"path": "src/db/a.py"}),
        )
    )
    ref = _reference(entry)
    changes: dict[str, dict[str, JsonValue]] = {
        "missing": {"entry_id": "missing"},
        "stale_hash": {"expected_content_sha256": "b" * 64},
        "stale_revision": {"expected_revision": 2},
    }
    ref.update(changes[reference])
    try:
        observed = await _runtime(reader).execute(
            ToolCall("read", "read_memory", {"references": [ref]}), "actor", 1
        )
        assert entry.content not in str(observed.result)
        assert isinstance(observed.result, dict)
        assert observed.result["entries"] == []
    finally:
        reader.end_run("actor")
        await store.close()


@pytest.mark.asyncio
async def test_mv2_16_no_remaining_context_tool_budget_prevents_private_read(
    tmp_path: Path,
) -> None:
    reader, store, private, _ = await _setup(tmp_path)
    before = (private / "memory.sqlite3").read_bytes()
    await store.close()
    reader.begin_run("zero")
    context = ContextAssembly(
        FullHistoryContext(), tools=_runtime(reader), progressive_memory=reader
    )
    try:
        with pytest.raises(ExtensionBudgetExhaustedError):
            await context.prepare((), "Start a task.", "zero", 1, 0)
        assert reader.index_for("zero") is None
        _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
    finally:
        reader.end_run("zero")
