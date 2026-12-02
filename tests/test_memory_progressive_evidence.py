"""Live evidence revocation, revision checks and storage fault recovery."""

import hashlib
import json
from dataclasses import asdict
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
from myagentrun.adapters.memory_evidence import JsonMemoryEvidenceSource
from myagentrun.adapters.trace import JsonlTraceWriter
from myagentrun.composition import RuntimeOptions, build_local_runtime
from myagentrun.domain import (
    AgentBudget,
    Event,
    ModelResponse,
    RunStatus,
    ToolCall,
    ToolStatus,
)
from myagentrun.domain.memory import (
    MemoryEntry,
    MemoryEvidenceFile,
    MemoryEvidenceGrant,
    MemoryKind,
)
from myagentrun.ports.memory import MemoryEvidenceError
from myagentrun.runtime.memory import MemoryService
from myagentrun.runtime.memory_reading import ProgressiveMemoryReader

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_mv2_11_source_changes_remove_the_card_without_mutating_committed_state(
    tmp_path: Path,
) -> None:
    reader, store, private, entry = await _setup(tmp_path)
    reader.begin_run("actor")
    runtime = _runtime(reader)
    before = (private / "memory.sqlite3").read_bytes()
    try:
        first = await runtime.execute(
            ToolCall("s", "search_memory", {"query": "sqlite"}), "actor", 1
        )
        assert "b_sqlite" in str(first.result)
        (private / "config.toml").write_text("changed = true\n")
        second = await runtime.execute(
            ToolCall("s2", "search_memory", {"query": "sqlite"}), "actor", 2
        )
        assert isinstance(second.result, dict)
        assert second.result["cards"] == []
        _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
        assert await store.get("alpha", entry.entry_id) == entry
    finally:
        reader.end_run("actor")
        await store.close()


@pytest.mark.asyncio
async def test_mv2_11_five_candidates_recheck_changed_bytes_and_revoked_grant_without_backfill(
    tmp_path: Path,
) -> None:
    _, store, private, _ = await _setup(tmp_path)
    grants: list[MemoryEvidenceGrant] = []
    entries: list[MemoryEntry] = []
    for letter in "abcdef":
        configuration = private / (letter + ".toml")
        configuration.write_text("use_uv = true\n")
        document = json.loads((private / "bundle.json").read_text())
        document["configuration"]["path"] = configuration.name
        document["source_run_id"] = "source_" + letter
        raw = json.dumps(document, sort_keys=True).encode()
        bundle = private / (letter + ".json")
        bundle.write_bytes(raw)
        grant = MemoryEvidenceGrant(
            letter, MemoryEvidenceFile(bundle.name, hashlib.sha256(raw).hexdigest())
        )
        grants.append(grant)
        service = MemoryService(
            store,
            project_id="alpha",
            applicable_version="v1",
            evidence=JsonMemoryEvidenceSource(
                private, workspace=tmp_path / "workspace", grants=(grant,)
            ),
        )
        proposal = MemoryEntry.propose(
            letter,
            "alpha",
            MemoryKind.ENVIRONMENT,
            topic="probe_" + letter,
            content="Use uv.",
            source_run_id="source_" + letter,
            applicable_version="v1",
        )
        await store.create(proposal)
        await service.validate(letter, expected_revision=1, evidence_id=letter)
        approved = await service.approve(
            letter,
            expected_revision=1,
            content_sha256=proposal.content_sha256,
            approver="fixture_operator",
            approved_at="2026-01-01T00:00:00+00:00",
        )
        assert approved.approval_sha256 is not None
        entries.append(
            await service.commit(
                letter, expected_revision=1, approval_sha256=approved.approval_sha256
            )
        )
    active = MemoryService(
        store,
        project_id="alpha",
        applicable_version="v1",
        evidence=JsonMemoryEvidenceSource(
            private, workspace=tmp_path / "workspace", grants=tuple(grants)
        ),
    )

    async def verify(entry: MemoryEntry) -> None:
        await active.check_source(entry)

    reader = ProgressiveMemoryReader(
        store,
        project_id="alpha",
        applicable_version="v1",
        validate_source=verify,
        check_content=active.check_content,
    )
    reader.begin_run("sources")
    before = (private / "memory.sqlite3").read_bytes()
    try:
        await reader.search("sources", query="probe")
        (private / "a.toml").write_text("changed = true\n")
        active = MemoryService(
            store,
            project_id="alpha",
            applicable_version="v1",
            evidence=JsonMemoryEvidenceSource(
                private,
                workspace=tmp_path / "workspace",
                grants=tuple(g for g in grants if g.evidence_id != "b"),
            ),
        )
        payload = await reader.search("sources", query="probe")
        cards = payload["cards"]
        assert isinstance(cards, list)
        assert [card["entry_id"] for card in cards if isinstance(card, dict)] == ["c", "d", "e"]
        assert "f" not in [card["entry_id"] for card in cards if isinstance(card, dict)]
        assert isinstance(payload["omissions"], list)
        assert {row["entry_id"] for row in payload["omissions"] if isinstance(row, dict)} == {
            "a",
            "b",
            "f",
        }
        assert str(private) not in str(payload)
        _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
    finally:
        reader.end_run("sources")
        await store.close()


@pytest.mark.parametrize("fault", ["store", "source"])
@pytest.mark.asyncio
async def test_mv2_17_storage_and_evidence_failures_are_structured_and_recover_next_run(
    tmp_path: Path, fault: str
) -> None:
    armed = False

    def storage_fault(stage: str) -> None:
        if armed and fault == "store" and stage == "before_storage_read":
            raise OSError("fixture storage fault")

    _, store, private, _ = await _setup(tmp_path, transaction_observer=storage_fault)
    service = MemoryService(
        store,
        project_id="alpha",
        applicable_version="v1",
        evidence=JsonMemoryEvidenceSource(
            private,
            workspace=tmp_path / "workspace",
            grants=_configuration(private).evidence_grants,
        ),
    )

    async def source_fault(entry: MemoryEntry) -> None:
        if armed and fault == "source":
            raise MemoryEvidenceError("memory_evidence_unavailable")
        await service.check_source(entry)

    reader = ProgressiveMemoryReader(
        store,
        project_id="alpha",
        applicable_version="v1",
        validate_source=source_fault,
        check_content=service.check_content,
    )
    reader.begin_run("first")
    before = (private / "memory.sqlite3").read_bytes()
    try:
        armed = True
        result = await _runtime(reader).execute(
            ToolCall("s", "search_memory", {"query": "sqlite"}), "first", 1
        )
        if fault == "store":
            assert result.status is ToolStatus.FAILED
        else:
            assert result.status is ToolStatus.SUCCEEDED
            assert isinstance(result.result, dict)
            assert result.result["cards"] == []
            assert "memory_evidence_unavailable" in str(result.result)
        reader.end_run("first")
        reader.begin_run("second")
        armed = False
        restored = await reader.search("second", query="sqlite")
        assert "b_sqlite" in str(restored["cards"])
        _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
    finally:
        reader.end_run("first" if armed else "second")
        await store.close()


@pytest.mark.asyncio
async def test_mv2_12_current_revision_is_checked_against_the_frozen_reference(
    tmp_path: Path,
) -> None:
    reader, store, private, entry = await _setup(tmp_path)
    reader.begin_run("actor")
    runtime = _runtime(reader)
    try:
        await runtime.execute(ToolCall("s", "search_memory", {"query": "sqlite"}), "actor", 1)
        revised = entry.revise(content="New rule, requiring new approval.", expected_revision=1)
        await store.replace(entry, revised)
        result = await runtime.execute(
            ToolCall("r", "read_memory", {"references": [_reference(entry)]}), "actor", 2
        )
        assert entry.content not in str(result.result)
        assert revised.content not in str(result.result)
        assert "memory_not_available" in str(result.result)
        assert await store.get("alpha", entry.entry_id) == revised
        assert (private / "memory.sqlite3").is_file()
        new_entry = await _commit_fixture(
            store,
            private,
            MemoryEntry.propose(
                "new_rule",
                "alpha",
                MemoryKind.ENVIRONMENT,
                topic="new_rule",
                content="Use uv.",
                source_run_id="source_one",
                applicable_version="v1",
            ),
        )
        new_result = await runtime.execute(
            ToolCall("new", "read_memory", {"references": [_reference(new_entry)]}), "actor", 3
        )
        assert isinstance(new_result.result, dict)
        assert new_result.result["entries"] == []
        new_search = await reader.search("actor", query="new_rule")
        assert new_search["cards"] == []
    finally:
        reader.end_run("actor")
        await store.close()


@pytest.mark.parametrize("change", ["evidence", "revise", "reject"])
@pytest.mark.asyncio
async def test_mv2_11_12_external_change_withdraws_previously_visible_body_in_actual_loop(
    tmp_path: Path,
    change: str,
) -> None:
    _, store, private, entry = await _setup(tmp_path)
    await store.close()
    workspace = tmp_path / "workspace"
    (workspace / "src/db").mkdir(parents=True)
    (workspace / "src/db/a.py").write_text("value = 1\n")
    database = private / "memory.sqlite3"
    before = database.read_bytes()
    writer = SQLiteMemoryStore(database, allowed_root=private, workspace=workspace)
    operator = MemoryService(writer, project_id="alpha", applicable_version="v1")
    changed = False

    async def change_authority(event: Event) -> None:
        nonlocal changed
        if event.data.get("call_id") != "read_again":
            return
        if change == "evidence":
            (private / "config.toml").write_text("changed = true\n")
        elif change == "revise":
            await operator.revise(
                entry.entry_id, expected_revision=1, content="New unapproved rule."
            )
        else:
            await operator.reject(entry.entry_id, expected_revision=1)
        changed = True

    model = ScriptedModel(
        [
            ModelResponse(tool_calls=(ToolCall("file", "read_file", {"path": "src/db/a.py"}),)),
            *(
                ModelResponse(
                    tool_calls=(ToolCall(name, "read_memory", {"references": [_reference(entry)]}),)
                )
                for name in ("read_before", "read_again", "read_stale")
            ),
            ModelResponse("done"),
        ]
    )
    runtime = build_local_runtime(
        workspace=workspace,
        model=model,
        options=RuntimeOptions(
            memory=_configuration(private),
            enabled_tools=frozenset({"read_file", "read_memory"}),
        ),
        budget=AgentBudget(
            max_steps=12, max_tokens=8000, max_tool_calls=16, max_duration_seconds=30
        ),
    )
    runtime.events.subscribe("memory_read_completed", change_authority)
    runtime.events.subscribe("*", JsonlTraceWriter(tmp_path / "trace.jsonl"))
    try:
        result = await runtime.agent.run("Inspect the SQLite module.", run_id="external-change")
        assert result.status is RunStatus.FINISHED
        assert changed
        assert len(model.requests) == 5
        assert entry.content in str(model.requests[2].messages)
        assert all(entry.content not in str(request.messages) for request in model.requests[3:])
        factual = {message.tool_call_id: message for message in result.history}
        assert entry.content in factual["read_before"].content
        assert entry.content in factual["read_again"].content
        assert entry.content not in factual["read_stale"].content
        rows = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
        assert any(
            row["name"] == "tool_call_completed" and entry.content in str(row["data"])
            for row in rows
        )
        assert any(
            row["name"] == "memory_index_prepared"
            and any(
                item.get("entry_id") == entry.entry_id for item in row["data"].get("omissions", [])
            )
            for row in rows
        )
        if change == "evidence":
            assert await writer.get("alpha", entry.entry_id) == entry
            _assert_database_unchanged(tmp_path, before, database)
        else:
            assert await writer.get("alpha", entry.entry_id) != entry
            assert database.read_bytes() != before
        (tmp_path / "memory_requests.json").write_text(
            json.dumps([asdict(request) for request in model.requests], ensure_ascii=False) + "\n"
        )
    finally:
        if runtime.close is not None:
            await runtime.close()
        await writer.close()
