"""Project Memory permission checks and stored eligibility."""

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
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
from myagentrun.domain import (
    JsonValue,
    ToolCall,
    ToolStatus,
)
from myagentrun.domain.memory import (
    MemoryEntry,
    MemoryEvidenceFile,
    MemoryEvidenceGrant,
    MemoryKind,
)
from myagentrun.runtime import EventBus
from myagentrun.runtime.memory_reading import memory_reading_tools
from myagentrun.tools import PermissionPolicy, ToolRegistry, ToolRuntime

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_mv2_13_permissions_precede_store_access_and_views_do_not_cross_runs(
    tmp_path: Path,
) -> None:
    reader, store, private, entry = await _setup(tmp_path)
    reader.begin_run("actor")
    denied = _runtime(reader, allow=False)
    before = (private / "memory.sqlite3").read_bytes()
    try:
        await store.close()
        cases: tuple[tuple[str, dict[str, JsonValue]], ...] = (
            ("prepare_memory_index", {}),
            ("search_memory", {"query": "sqlite"}),
            ("read_memory", {"references": [_reference(entry)]}),
        )
        for name, args in cases:
            observed = await denied.execute(ToolCall("d", name, args), "actor", 1)
            assert observed.status is ToolStatus.DENIED
        _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
        reader.end_run("actor")
        reader.begin_run("next")
        assert reader.index_for("actor") is None
        assert reader.selection_for("next").entries == ()
    finally:
        reader.end_run("next")
        await store.close()


@pytest.mark.parametrize("missing", ["memory.read", "memory.evidence.read"])
@pytest.mark.asyncio
async def test_mv2_13_each_required_capability_is_checked_before_private_io(
    tmp_path: Path, missing: str
) -> None:
    reader, store, private, entry = await _setup(tmp_path)
    registry = ToolRegistry()
    for tool in memory_reading_tools(reader):
        registry.register(tool)
    runtime = ToolRuntime(
        registry,
        PermissionPolicy(frozenset({"memory.read", "memory.evidence.read"} - {missing})),
        EventBus(),
    )
    await store.close()
    reader.begin_run("denied")
    before = (private / "memory.sqlite3").read_bytes()
    try:
        calls: tuple[tuple[str, dict[str, JsonValue]], ...] = (
            ("prepare_memory_index", {}),
            ("search_memory", {"query": "sqlite"}),
            ("read_memory", {"references": [_reference(entry)]}),
        )
        for name, arguments in calls:
            observed = await runtime.execute(ToolCall("denied", name, arguments), "denied", 1)
            assert observed.status is ToolStatus.DENIED
        _assert_database_unchanged(tmp_path, before, private / "memory.sqlite3")
    finally:
        reader.end_run("denied")


@pytest.mark.asyncio
async def test_mv2_09_real_store_foreign_version_and_unapproved_rows_are_unavailable(
    tmp_path: Path,
) -> None:
    reader, store, private, _ = await _setup(tmp_path)
    for project, version, entry_id in (("beta", "v1", "foreign"), ("alpha", "v0", "old")):
        document = json.loads((private / "bundle.json").read_bytes())
        document.update(project_id=project, applicable_version=version)
        raw = json.dumps(document, sort_keys=True).encode()
        filename = f"{entry_id}_bundle.json"
        (private / filename).write_bytes(raw)
        grant = MemoryEvidenceGrant(
            entry_id, MemoryEvidenceFile(filename, hashlib.sha256(raw).hexdigest())
        )
        evidence = await JsonMemoryEvidenceSource(
            private, workspace=tmp_path / "workspace", grants=(grant,)
        ).resolve(entry_id)
        proposal = MemoryEntry.propose(
            entry_id,
            project,
            MemoryKind.ENVIRONMENT,
            topic=entry_id,
            content="Unavailable private knowledge.",
            source_run_id="source_one",
            applicable_version=version,
        )
        validated = proposal.validate(evidence)
        approved = validated.approve(
            expected_revision=1,
            content_sha256=validated.content_sha256,
            approver="fixture_operator",
            approved_at="2026-01-01T00:00:00+00:00",
        )
        committed = approved.commit(expected_revision=1, approval_sha256=approved.approval_sha256)
        await store.create(proposal)
        for before, after in ((proposal, validated), (validated, approved), (approved, committed)):
            await store.replace(before, after)
    proposal = MemoryEntry.propose(
        "candidate",
        "alpha",
        MemoryKind.ENVIRONMENT,
        topic="candidate",
        content="Unapproved private knowledge.",
        source_run_id="source_one",
        applicable_version="v1",
    )
    await store.create(proposal)
    rejected_proposal = MemoryEntry.propose(
        "rejected",
        "alpha",
        MemoryKind.ENVIRONMENT,
        topic="rejected",
        content="Rejected private knowledge.",
        source_run_id="source_one",
        applicable_version="v1",
    )
    await store.create(rejected_proposal)
    await store.replace(rejected_proposal, rejected_proposal.reject(expected_revision=1))
    database_before = (private / "memory.sqlite3").read_bytes()
    reader.begin_run("actor")
    runtime = _runtime(reader)
    try:
        prepared = await runtime.execute(ToolCall("index", "prepare_memory_index", {}), "actor", 1)
        assert isinstance(prepared.result, dict)
        assert "b_sqlite" in str(prepared.result["cards"])
        for hidden in ("foreign", "old", "candidate", "rejected"):
            assert hidden not in str(prepared.result["cards"])
            hidden_entry = await store.get("beta" if hidden == "foreign" else "alpha", hidden)
            assert hidden_entry is not None
            reference = _reference(hidden_entry)
            read = await runtime.execute(
                ToolCall("read", "read_memory", {"references": [reference]}), "actor", 2
            )
            assert isinstance(read.result, dict)
            assert read.result["entries"] == []
            assert read.result["omissions"] == [
                {"entry_id": hidden, "reason": "memory_not_available"}
            ]
            assert "private knowledge" not in str(read.result)
        searched = await reader.search("actor", query="private knowledge")
        assert searched["cards"] == []
        assert "private knowledge" not in str(reader.messages_for("actor"))
        _assert_database_unchanged(tmp_path, database_before, private / "memory.sqlite3")
    finally:
        reader.end_run("actor")
        await store.close()


@pytest.mark.asyncio
async def test_mv2_10_old_conflicting_database_is_filtered_without_rewriting_it(
    tmp_path: Path,
) -> None:
    reader, store, private, entry = await _setup(tmp_path)
    grant = _configuration(private).evidence_grants[0]
    evidence = await JsonMemoryEvidenceSource(
        private, workspace=tmp_path / "workspace", grants=(grant,)
    ).resolve("configuration")
    # A deliberately inconsistent legacy database, outside the normal maintenance writer.
    # Each record is structurally valid and source-bound; their combined topics conflict.
    records: list[MemoryEntry] = []
    for entry_id, topic, body in (
        ("conflict", "sqlite_cancel", "Use a different cancellation rule."),
        ("duplicate_a", "runner", "Use the configured runner."),
        ("duplicate_b", "runner", "Use the configured runner."),
    ):
        proposal = MemoryEntry.propose(
            entry_id,
            "alpha",
            MemoryKind.ENVIRONMENT,
            topic=topic,
            content=body,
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
        records.append(
            approved.commit(expected_revision=1, approval_sha256=approved.approval_sha256)
        )
    database = private / "memory.sqlite3"
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.deserialize(database.read_bytes())
        for record in records:
            connection.execute(
                "INSERT INTO entries VALUES (?, ?, ?)",
                (
                    record.project_id,
                    record.entry_id,
                    json.dumps(asdict(record)),
                ),
            )
        connection.commit()
        database.write_bytes(connection.serialize())
    database_before = database.read_bytes()
    reader.begin_run("actor")
    try:
        observed = await _runtime(reader).execute(
            ToolCall("index", "prepare_memory_index", {}), "actor", 1
        )
        assert observed.status is ToolStatus.SUCCEEDED
        assert isinstance(observed.result, dict)
        cards = observed.result["cards"]
        assert isinstance(cards, list)
        assert [card["entry_id"] for card in cards if isinstance(card, dict)] == ["duplicate_a"]
        assert entry.content not in str(observed.result)
        assert "topic_conflict" in str(observed.result["omissions"])
        assert "duplicate_topic" in str(observed.result["omissions"])
        _assert_database_unchanged(tmp_path, database_before, database)
    finally:
        reader.end_run("actor")
        await store.close()
