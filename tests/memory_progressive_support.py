"""Shared SQLite and evidence fixtures for progressive Memory contracts."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from myagentrun.adapters.memory import SQLiteMemoryStore
from myagentrun.adapters.memory_evidence import JsonMemoryEvidenceSource
from myagentrun.domain import (
    JsonValue,
)
from myagentrun.domain.memory import (
    MemoryConfig,
    MemoryEntry,
    MemoryEvidenceFile,
    MemoryEvidenceGrant,
    MemoryKind,
)
from myagentrun.runtime import EventBus
from myagentrun.runtime.memory import MemoryService
from myagentrun.runtime.memory_reading import ProgressiveMemoryReader, memory_reading_tools
from myagentrun.tools import PermissionPolicy, ToolRegistry, ToolRuntime


async def _setup(
    root: Path,
    *,
    error_type: str | None = None,
    read_token_limit: int = 2048,
    transaction_observer: Callable[[str], None] | None = None,
) -> tuple[ProgressiveMemoryReader, SQLiteMemoryStore, Path, MemoryEntry]:
    workspace, private = root / "workspace", root / "private"
    workspace.mkdir()
    private.mkdir()
    configuration = b"use_uv = true\n"
    (private / "config.toml").write_bytes(configuration)
    document = json.dumps(
        {
            "schema_version": "1.0",
            "kind": "operator_configuration",
            "project_id": "alpha",
            "applicable_version": "v1",
            "source_run_id": "source_one",
            "configuration": {
                "path": "config.toml",
                "sha256": hashlib.sha256(configuration).hexdigest(),
            },
            "confirmed_by": "fixture_operator",
            "confirmed_at": "2026-01-01T00:00:00+00:00",
        },
        sort_keys=True,
    ).encode()
    (private / "bundle.json").write_bytes(document)
    grant = MemoryEvidenceGrant(
        "configuration", MemoryEvidenceFile("bundle.json", hashlib.sha256(document).hexdigest())
    )
    source = JsonMemoryEvidenceSource(private, workspace=workspace, grants=(grant,))
    store = SQLiteMemoryStore(
        private / "memory.sqlite3",
        allowed_root=private,
        workspace=workspace,
        transaction_observer=transaction_observer,
    )
    service = MemoryService(store, project_id="alpha", applicable_version="v1", evidence=source)
    proposal = MemoryEntry.propose(
        "b_sqlite",
        "alpha",
        MemoryKind.ENVIRONMENT,
        topic="sqlite_cancel",
        content="Cancellation requires readback.",
        source_run_id="source_one",
        applicable_version="v1",
        paths=("src/db",),
        error_type=error_type,
    )
    await store.create(proposal)
    validated = await service.validate("b_sqlite", expected_revision=1, evidence_id="configuration")
    approved = await service.approve(
        "b_sqlite",
        expected_revision=1,
        content_sha256=validated.content_sha256,
        approver="fixture_operator",
        approved_at="2026-01-01T00:00:00+00:00",
    )
    assert approved.approval_sha256 is not None
    entry = await service.commit(
        "b_sqlite", expected_revision=1, approval_sha256=approved.approval_sha256
    )
    reader = ProgressiveMemoryReader(
        store,
        project_id="alpha",
        applicable_version="v1",
        validate_source=service.check_source,
        check_content=service.check_content,
        read_token_limit=read_token_limit,
    )
    return reader, store, private, entry


def _runtime(reader: ProgressiveMemoryReader, *, allow: bool = True) -> ToolRuntime:
    registry = ToolRegistry()
    for tool in memory_reading_tools(reader):
        registry.register(tool)
    return ToolRuntime(
        registry,
        PermissionPolicy(
            frozenset({"memory.read", "memory.evidence.read"}) if allow else frozenset()
        ),
        EventBus(),
    )


def _reference(entry: MemoryEntry) -> dict[str, JsonValue]:
    return {
        "entry_id": entry.entry_id,
        "expected_revision": entry.revision,
        "expected_content_sha256": entry.content_sha256,
    }


def _configuration(private: Path) -> MemoryConfig:
    grant = MemoryEvidenceGrant(
        "configuration",
        MemoryEvidenceFile(
            "bundle.json", hashlib.sha256((private / "bundle.json").read_bytes()).hexdigest()
        ),
    )
    return MemoryConfig(
        "alpha",
        "v1",
        str(private / "memory.sqlite3"),
        str(private),
        evidence_root=str(private),
        evidence_grants=(grant,),
        retrieval_mode="progressive_v2",
    )


def _assert_database_unchanged(root: Path, before: bytes, database: Path) -> None:
    after = database.read_bytes()
    (root / "memory_effects.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "scope": "private Memory fixture database bytes",
                "before_sha256": hashlib.sha256(before).hexdigest(),
                "after_sha256": hashlib.sha256(after).hexdigest(),
                "unchanged": before == after,
            },
            sort_keys=True,
        )
        + "\n"
    )
    assert after == before


async def _commit_fixture(
    store: SQLiteMemoryStore, private: Path, proposal: MemoryEntry
) -> MemoryEntry:
    """Use the real, separate operator lifecycle for synthetic test knowledge."""
    source = JsonMemoryEvidenceSource(
        private,
        workspace=private.parent / "workspace",
        grants=_configuration(private).evidence_grants,
    )
    service = MemoryService(store, project_id="alpha", applicable_version="v1", evidence=source)
    await store.create(proposal)
    await service.validate(proposal.entry_id, expected_revision=1, evidence_id="configuration")
    approved = await service.approve(
        proposal.entry_id,
        expected_revision=1,
        content_sha256=proposal.content_sha256,
        approver="fixture_operator",
        approved_at="2026-01-01T00:00:00+00:00",
    )
    assert approved.approval_sha256 is not None
    return await service.commit(
        proposal.entry_id, expected_revision=1, approval_sha256=approved.approval_sha256
    )
