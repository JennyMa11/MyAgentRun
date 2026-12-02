"""Project Memory input, tool and token bounds plus cancellation."""

import asyncio
import json
import threading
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
from myagentrun.adapters.memory_evidence import JsonMemoryEvidenceSource
from myagentrun.composition import RuntimeComponents, RuntimeOptions, build_local_runtime
from myagentrun.config import ConfigError, resolve_config
from myagentrun.domain import (
    AgentBudget,
    JsonValue,
    Message,
    ModelResponse,
    Role,
    RunStatus,
    TokenUsage,
    ToolCall,
    ToolObservation,
    ToolStatus,
    estimate_tokens,
)
from myagentrun.domain.memory import (
    MIN_INDEX_TOKENS,
    MIN_READ_TOKENS,
    MemoryConfig,
    MemoryEntry,
    MemoryKind,
    MemoryValidationError,
)
from myagentrun.domain.memory_discovery import MemoryReference
from myagentrun.runtime.memory import MemoryService
from myagentrun.runtime.memory_reading import ProgressiveMemoryReader
from myagentrun.tools import PermissionPolicy

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_mv2_15_maximum_bodies_and_single_card_cap_bound_the_entire_projection(
    tmp_path: Path,
) -> None:
    reader, store, private, _ = await _setup(tmp_path)
    entries = [
        await _commit_fixture(
            store,
            private,
            MemoryEntry.propose(
                "body_" + letter,
                "alpha",
                MemoryKind.ENVIRONMENT,
                topic="body_" + letter,
                content="x" * 2048,
                source_run_id="source_one",
                applicable_version="v1",
            ),
        )
        for letter in "abcdef"
    ]
    reader.begin_run("bounded")
    before = (private / "memory.sqlite3").read_bytes()
    try:
        index = await reader.search("bounded", prepare=True)
        search = await reader.search("bounded", query="body")
        result = await reader.read(
            "bounded", tuple(MemoryReference(e.entry_id, 1, e.content_sha256) for e in entries[:5])
        )
        for payload, key, cap in (
            (index, "cards", 512),
            (search, "cards", 512),
            (result, "entries", 2048),
        ):
            text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            assert estimate_tokens((Message(Role.TOOL, text),)) <= cap
            assert len(text.encode()) <= 16 * 1024
            items = payload[key]
            assert isinstance(items, list)
            assert len(items) <= 5
        rows = result["entries"]
        assert isinstance(rows, list)
        assert 0 < len(rows) < 5
        assert all(isinstance(row, dict) and row["content"] == "x" * 2048 for row in rows)
        assert result["truncated"] is True
        assert result["omission_reason"] == "token_limit"
        assert estimate_tokens(reader.messages_for("bounded")) <= 2560
        source = JsonMemoryEvidenceSource(
            private,
            workspace=tmp_path / "workspace",
            grants=_configuration(private).evidence_grants,
        )
        service = MemoryService(store, project_id="alpha", applicable_version="v1", evidence=source)
        narrow = ProgressiveMemoryReader(
            store,
            project_id="alpha",
            applicable_version="v1",
            validate_source=service.check_source,
            check_content=service.check_content,
            index_token_limit=300,
            search_token_limit=300,
        )
        narrow.begin_run("narrow")
        try:
            for prepare in (False, True):
                payload = await narrow.search(
                    "narrow", query=None if prepare else "body", prepare=prepare
                )
                assert isinstance(payload["cards"], list)
                assert len(payload["cards"]) == 1
                assert payload["truncated"] is True
                assert payload["omission_reason"] == "token_limit"
        finally:
            narrow.end_run("narrow")
        _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
    finally:
        reader.end_run("bounded")
        await store.close()


@pytest.mark.asyncio
async def test_mv2_15_read_budget_keeps_whole_rules_and_records_omission(tmp_path: Path) -> None:
    reader, store, private, entry = await _setup(tmp_path, read_token_limit=90)
    reader.begin_run("actor")
    reader.observe(
        ToolObservation(
            "file",
            "read_file",
            ToolStatus.SUCCEEDED,
            effective_call=ToolCall("file", "read_file", {"path": "src/db/a.py"}),
        )
    )
    before = (private / "memory.sqlite3").read_bytes()
    try:
        observed = await _runtime(reader).execute(
            ToolCall("read", "read_memory", {"references": [_reference(entry)]}), "actor", 1
        )
        assert observed.status is ToolStatus.SUCCEEDED
        assert isinstance(observed.result, dict)
        assert observed.result["entries"] == []
        assert observed.result["truncated"] is True
        assert observed.result["token_omission_count"] == 1
        assert observed.result["omission_reason"] == "token_limit"
        actual = estimate_tokens(
            (
                Message(
                    Role.TOOL,
                    json.dumps(
                        observed.result, sort_keys=True, ensure_ascii=False, separators=(",", ":")
                    ),
                ),
            )
        )
        assert actual <= 90
        assert entry.content[:10] not in str(observed.result)
        _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
    finally:
        reader.end_run("actor")
        await store.close()


@pytest.mark.asyncio
async def test_mv2_17_cancellation_waits_for_storage_and_next_run_has_a_fresh_view(
    tmp_path: Path,
) -> None:
    started, release = threading.Event(), threading.Event()
    armed = False

    def observer(stage: str) -> None:
        if armed and stage == "before_storage_read":
            started.set()
            if not release.wait(timeout=5):
                raise RuntimeError("fixture release deadline")

    reader, store, private, _ = await _setup(tmp_path, transaction_observer=observer)
    before = (private / "memory.sqlite3").read_bytes()
    reader.begin_run("first")
    armed = True
    pending = asyncio.create_task(reader.search("first", query="sqlite"))
    try:
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 3), timeout=4)
        pending.cancel()
        await asyncio.sleep(0)
        assert not pending.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        reader.end_run("first")
        armed = False
        reader.begin_run("second")
        assert reader.index_for("second") is None
        result = await reader.search("second", prepare=True)
        assert "b_sqlite" in str(result["cards"])
        _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
    finally:
        release.set()
        if not pending.done():
            await pending
        reader.end_run("second" if not armed else "first")
        await store.close()


@pytest.mark.parametrize("stop", ["tool_budget", "input_budget", "permission"])
@pytest.mark.asyncio
async def test_mv2_16_preparation_stops_before_model_and_releases_the_run(
    tmp_path: Path, stop: str
) -> None:
    _, store, private, _ = await _setup(tmp_path)
    await store.close()
    before = (private / "memory.sqlite3").read_bytes()
    model = ScriptedModel([ModelResponse("must not run")])
    runtime = build_local_runtime(
        workspace=tmp_path / "workspace",
        model=model,
        options=RuntimeOptions(
            memory=_configuration(private),
            enabled_tools=frozenset({"read_file"}),
            context_input_budget=1 if stop == "input_budget" else 8192,
        ),
        budget=AgentBudget(
            max_steps=12,
            max_tokens=8000,
            max_tool_calls=1 if stop == "tool_budget" else 16,
            max_duration_seconds=30,
        ),
        components=RuntimeComponents(
            permissions=PermissionPolicy() if stop == "permission" else None
        ),
    )
    try:
        for run in ("first", "second"):
            result = await runtime.agent.run("Inspect the module.", run_id=run)
            assert result.status is (
                RunStatus.BUDGET_EXHAUSTED if stop == "tool_budget" else RunStatus.FAILED
            )
            assert result.tool_calls == 1
            assert result.token_usage.total_tokens == 0
        assert model.requests == []
        _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
    finally:
        if runtime.close is not None:
            await runtime.close()


@pytest.mark.parametrize("usage", ["overrun", "unknown"])
@pytest.mark.asyncio
async def test_mv2_16_post_response_usage_stops_followup_reads_and_proposals(
    tmp_path: Path, usage: str
) -> None:
    _, store, private, entry = await _setup(tmp_path)
    await store.close()
    before = (private / "memory.sqlite3").read_bytes()
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall("read", "read_memory", {"references": [_reference(entry)]}),
                    ToolCall(
                        "propose",
                        "propose_memory",
                        {"kind": "diagnosis", "topic": "new_rule", "content": "Must not persist."},
                    ),
                ),
                usage=TokenUsage(100, 20) if usage == "overrun" else TokenUsage(),
                usage_known=usage != "unknown",
            ),
            ModelResponse("must not run"),
        ]
    )
    runtime = build_local_runtime(
        workspace=tmp_path / "workspace",
        model=model,
        options=RuntimeOptions(
            memory=_configuration(private),
            enabled_tools=frozenset({"read_memory", "propose_memory"}),
        ),
        budget=AgentBudget(
            max_steps=12, max_tokens=100, max_tool_calls=16, max_duration_seconds=30
        ),
    )
    try:
        result = await runtime.agent.run("Inspect prior knowledge.", run_id="actor")
        assert result.status is RunStatus.BUDGET_EXHAUSTED
        assert len(model.requests) == 1
        assert result.tool_calls == 1  # only Context preparation executed
        assert result.token_usage.total_tokens == (120 if usage == "overrun" else 0)
        assert result.unknown_usage_calls == (1 if usage == "unknown" else 0)
        _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
    finally:
        if runtime.close is not None:
            await runtime.close()


def test_a_token_limit_that_cannot_hold_an_empty_envelope_is_rejected_at_config(
    tmp_path: Path,
) -> None:
    """A legal-looking limit must not fail later, on every model step.

    ``ge=1`` accepted limits far below the fixed card envelope, so
    ``prepare_memory_index`` raised ``memory_output_budget_exhausted`` at runtime
    and blocked the model request instead of returning a bounded empty result.
    """
    settings: dict[str, JsonValue] = {
        "project_id": "alpha",
        "applicable_version": "v1",
        "database": str(tmp_path / "private" / "memory.sqlite3"),
        "storage_root": str(tmp_path / "private"),
        "retrieval_mode": "progressive_v2",
    }
    for field, minimum in (
        ("index_token_limit", MIN_INDEX_TOKENS),
        ("search_token_limit", MIN_INDEX_TOKENS),
        ("read_token_limit", MIN_READ_TOKENS),
    ):
        accepted = resolve_config(cli={"memory": {**settings, field: minimum}}, environ={})
        assert accepted.options.memory is not None
        with pytest.raises(ConfigError):
            resolve_config(cli={"memory": {**settings, field: minimum - 1}}, environ={})


def test_a_reader_whose_measured_envelope_exceeds_its_limit_is_rejected() -> None:
    """A real tokenizer may cost more than the estimate, so check the assembled one.

    Rejecting at assembly keeps the failure at configuration time instead of
    surfacing as a blocked prepare on the first model step.
    """

    async def _resolved() -> None:
        return None

    class _Store:
        pass

    reader = ProgressiveMemoryReader(
        _Store(),  # type: ignore[arg-type]
        project_id="alpha",
        applicable_version="v1",
        validate_source=_resolved,  # type: ignore[arg-type]
        check_content=lambda _entry: None,
        index_token_limit=MIN_INDEX_TOKENS,
        search_token_limit=MIN_INDEX_TOKENS,
        read_token_limit=MIN_READ_TOKENS,
    )
    reader.count_tokens = lambda _messages: 10_000
    with pytest.raises(ValueError, match="memory_output_budget_unusable"):
        reader.validate_output_limits()


def test_the_documented_minimum_limits_really_hold_an_empty_envelope(
    tmp_path: Path,
) -> None:
    """Pin the constants to the measured envelope, not to a guess.

    One token below the documented minimum must be unusable, and the minimum itself
    must be usable under the shared estimator — otherwise the check either rejects
    a working configuration or lets a failing one through.
    """
    private = tmp_path / "private"
    private.mkdir()

    def config(limit: int) -> MemoryConfig:
        return MemoryConfig(
            "alpha",
            "v1",
            str(private / "memory.sqlite3"),
            str(private),
            retrieval_mode="progressive_v2",
            index_token_limit=limit,
            search_token_limit=limit,
            read_token_limit=MIN_READ_TOKENS,
        )

    service = MemoryService(
        object(),  # type: ignore[arg-type]
        project_id="alpha",
        applicable_version="v1",
        config=config(MIN_INDEX_TOKENS),
    )
    assert service.reader is not None
    service.reader.validate_output_limits()

    with pytest.raises(MemoryValidationError, match="memory_config_invalid"):
        config(MIN_INDEX_TOKENS - 1)


def test_a_stricter_assembled_tokenizer_is_rejected_before_the_run(tmp_path: Path) -> None:
    """The composition root rechecks with the real counter and refuses to start."""
    private = tmp_path / "private"
    private.mkdir()
    config = MemoryConfig(
        "alpha",
        "v1",
        str(private / "memory.sqlite3"),
        str(private),
        retrieval_mode="progressive_v2",
    )
    service = MemoryService(
        object(),  # type: ignore[arg-type]
        project_id="alpha",
        applicable_version="v1",
        config=config,
    )
    assert service.reader is not None
    service.reader.count_tokens = lambda _messages: 10_000
    with pytest.raises(ValueError, match="memory_output_budget_unusable"):
        service.reader.validate_output_limits()


@pytest.mark.parametrize("missing", [1, 2, 5])
@pytest.mark.asyncio
async def test_a_minimum_read_limit_survives_a_result_that_is_all_omissions(
    tmp_path: Path, missing: int
) -> None:
    """A legal minimum must not fail once omissions fill the envelope.

    Measuring an *empty* envelope let limits through that raised
    ``memory_output_budget_exhausted`` as soon as two references were stale, which
    blocked every prepare on a project with a handful of records.
    """
    reader, store, _, _entry = await _setup(tmp_path, read_token_limit=MIN_READ_TOKENS)
    reader.begin_run("actor")
    try:
        reader.observe(
            ToolObservation(
                "file",
                "read_file",
                ToolStatus.SUCCEEDED,
                effective_call=ToolCall("file", "read_file", {"path": "src/db/a.py"}),
            )
        )
        # Ids must look like real proposals ("memory_" + 32 hex), because the
        # envelope grows ~6 tokens per omission id and a short fixture id hid that.
        references = tuple(
            MemoryReference(f"memory_{index:032d}", 1, "0" * 64) for index in range(missing)
        )
        observed = await _runtime(reader).execute(
            ToolCall(
                "read",
                "read_memory",
                {
                    "references": [
                        {
                            "entry_id": ref.entry_id,
                            "expected_revision": ref.expected_revision,
                            "expected_content_sha256": ref.expected_content_sha256,
                        }
                        for ref in references
                    ]
                },
            ),
            "actor",
            1,
        )
        assert observed.status is ToolStatus.SUCCEEDED
        assert isinstance(observed.result, dict)
        assert observed.result["entries"] == []
        omissions = observed.result["omissions"]
        assert isinstance(omissions, list)
        assert len(omissions) == missing
    finally:
        reader.end_run("actor")
        await store.close()
