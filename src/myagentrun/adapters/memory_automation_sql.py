"""Candidate and publication transactions on an explicitly migrated store."""

import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict
from threading import Event

from pydantic import BaseModel, ConfigDict, ValidationError

from myagentrun.adapters import memory_schema as schema
from myagentrun.adapters.memory_database import MemoryDatabase
from myagentrun.domain.memory import (
    MAX_PROJECT_ENTRIES,
    MemoryEntry,
    MemoryValidationError,
)
from myagentrun.domain.memory_automation import (
    MAX_MEMORY_CANDIDATES,
    CandidateOutcome,
    CandidateTool,
    MemoryCandidate,
    MemoryConsolidationJob,
    MemoryPublicationAudit,
)
from myagentrun.ports.memory import MemoryStoreError


class _StoredCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source_run_id: str
    call_sha256: str
    tool: CandidateTool
    outcome: CandidateOutcome


def seal_candidates(
    db: MemoryDatabase,
    project_id: str,
    version: str,
    candidates: tuple[MemoryCandidate, ...],
    cancelled: Event,
) -> int:
    if not db.exists():
        raise MemoryStoreError("memory_automation_migration_required")
    try:
        with closing(db.connection()) as connection, connection:
            schema.require_automation(connection)
            connection.execute("BEGIN IMMEDIATE")
            changed = connection.executemany(
                "INSERT INTO memory_candidates"
                "(project_id,version,candidate_id,source_run_id,topic,payload)"
                " VALUES(?,?,?,?,?,?)"
                " ON CONFLICT(project_id,version,candidate_id) DO NOTHING",
                (
                    (
                        project_id,
                        version,
                        candidate.candidate_id,
                        candidate.source_run_id,
                        candidate.topic,
                        _StoredCandidate(**asdict(candidate)).model_dump_json(),
                    )
                    for candidate in candidates
                ),
            ).rowcount
            if not changed:
                return 0
            count = connection.execute(
                "SELECT count(*) FROM memory_candidates WHERE project_id=?", (project_id,)
            ).fetchone()[0]
            if count > MAX_MEMORY_CANDIDATES:
                raise MemoryStoreError("memory_candidate_limit")
            db.commit(connection, cancelled)
        db.after_commit()
        return changed
    except sqlite3.Error:
        raise MemoryStoreError("memory_transaction_failed") from None


def pending_candidates(
    db: MemoryDatabase, project_id: str, version: str
) -> tuple[MemoryCandidate, ...]:
    if not db.exists():
        raise MemoryStoreError("memory_automation_migration_required")
    try:
        with closing(db.connection()) as connection:
            schema.require_automation(connection)
            rows = connection.execute(
                "SELECT candidate_id,payload FROM memory_candidates "
                "WHERE project_id=? AND version=? AND processed=0 ORDER BY sequence LIMIT ?",
                (project_id, version, MAX_MEMORY_CANDIDATES + 1),
            ).fetchall()
            if len(rows) > MAX_MEMORY_CANDIDATES:
                raise MemoryStoreError("memory_candidate_limit")
            result = []
            for identity, payload in rows:
                record = _StoredCandidate.model_validate_json(payload)
                candidate = MemoryCandidate(
                    record.source_run_id, record.call_sha256, record.tool, record.outcome
                )
                if candidate.candidate_id != identity:
                    raise MemoryStoreError("memory_storage_corrupt")
                result.append(candidate)
            return tuple(result)
    except (sqlite3.Error, ValidationError, MemoryValidationError):
        raise MemoryStoreError("memory_storage_corrupt") from None


def publish_fact(
    db: MemoryDatabase,
    transitions: tuple[MemoryEntry, MemoryEntry, MemoryEntry, MemoryEntry],
    audit: MemoryPublicationAudit,
    cancelled: Event,
) -> bool:
    committed = transitions[-1]
    if not db.exists():
        raise MemoryStoreError("memory_automation_migration_required")
    try:
        with closing(db.connection()) as connection, connection:
            schema.require_automation(connection)
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                "SELECT payload FROM entries WHERE project_id=? LIMIT ?",
                (committed.project_id, MAX_PROJECT_ENTRIES + 1),
            ).fetchall()
            entries = tuple(schema.decode(row[0]) for row in rows)
            if any(entry.entry_id == committed.entry_id for entry in entries):
                return False
            if len(entries) >= MAX_PROJECT_ENTRIES:
                raise MemoryStoreError("memory_project_limit")
            for entry in entries:
                if (
                    entry.applicable_version == committed.applicable_version
                    and entry.topic == committed.topic
                    and entry.status in schema.VERIFIED
                ):
                    if entry.content_sha256 != committed.content_sha256:
                        raise MemoryStoreError("memory_topic_conflict")
                    return False
            connection.execute(
                "INSERT INTO entries VALUES (?,?,?)",
                (committed.project_id, committed.entry_id, schema.encode(committed)),
            )
            before = None
            for after in transitions:
                schema.append_history(connection, before, after)
                before = after
            connection.execute(
                "INSERT INTO memory_publications "
                "(project_id,entry_id,revision,rule_id,rule_version,rule_sha256,evidence_sha256)"
                " VALUES (?,?,?,?,?,?,?)",
                (
                    committed.project_id,
                    committed.entry_id,
                    committed.revision,
                    audit.rule_id,
                    audit.rule_version,
                    audit.rule_sha256,
                    audit.evidence_sha256,
                ),
            )
            db.commit(connection, cancelled)
        db.after_commit()
        return True
    except sqlite3.Error:
        raise MemoryStoreError("memory_transaction_failed") from None


def publication_for(db: MemoryDatabase, entry: MemoryEntry) -> MemoryPublicationAudit | None:
    try:
        with closing(db.connection()) as connection:
            schema.require_automation(connection)
            row = connection.execute(
                "SELECT rule_id,rule_version,rule_sha256,evidence_sha256 "
                "FROM memory_publications WHERE project_id=? AND entry_id=? AND revision=?",
                (entry.project_id, entry.entry_id, entry.revision),
            ).fetchone()
            if row is None:
                return None
            rule_id, rule_version, rule_sha256, evidence_sha256 = row
            if (
                not isinstance(rule_id, str)
                or type(rule_version) is not int
                or not isinstance(rule_sha256, str)
                or not isinstance(evidence_sha256, str)
            ):
                raise MemoryStoreError("memory_storage_corrupt")
            return MemoryPublicationAudit(rule_id, rule_version, rule_sha256, evidence_sha256)
    except sqlite3.Error:
        raise MemoryStoreError("memory_storage_corrupt") from None


def _change(
    db: MemoryDatabase, change: Callable[[sqlite3.Connection], bool], cancelled: Event
) -> bool:
    if not db.exists():
        raise MemoryStoreError("memory_automation_migration_required")
    try:
        with closing(db.connection()) as connection, connection:
            schema.require_automation(connection)
            connection.execute("BEGIN IMMEDIATE")
            if not change(connection):
                return False
            db.commit(connection, cancelled)
        db.after_commit()
        return True
    except sqlite3.Error:
        raise MemoryStoreError("memory_transaction_failed") from None


async def reserve_job(
    db: MemoryDatabase,
    project_id: str,
    version: str,
    job: MemoryConsolidationJob,
    candidates: tuple[MemoryCandidate, ...],
) -> bool:
    def reserve(connection: sqlite3.Connection) -> bool:
        count = connection.execute(
            "INSERT INTO memory_consolidation_jobs"
            "(project_id,version,input_sha256,run_id,owner_pid) VALUES(?,?,?,?,?)"
            " ON CONFLICT(project_id,version,input_sha256) DO NOTHING",
            (project_id, version, job.input_sha256, job.run_id, job.owner_pid),
        ).rowcount
        if not count:
            return False
        changed = connection.executemany(
            "UPDATE memory_candidates SET processed=1 WHERE project_id=? AND version=?"
            " AND candidate_id=? AND processed=0",
            ((project_id, version, candidate.candidate_id) for candidate in candidates),
        ).rowcount
        if changed != len(candidates):
            raise MemoryStoreError("memory_consolidation_candidates_stale")
        return True

    return await db.run(lambda cancelled: _change(db, reserve, cancelled))


def read_unfinished(
    db: MemoryDatabase,
    project_id: str,
    version: str,
) -> tuple[MemoryConsolidationJob, ...]:
    try:
        with closing(db.connection()) as connection:
            schema.require_automation(connection)
            rows = connection.execute(
                "SELECT input_sha256,run_id,owner_pid FROM memory_consolidation_jobs "
                "WHERE project_id=? AND version=? AND outcome IS NULL ORDER BY rowid",
                (project_id, version),
            ).fetchall()
            return tuple(MemoryConsolidationJob(*row) for row in rows)
    except (sqlite3.Error, MemoryValidationError):
        raise MemoryStoreError("memory_storage_corrupt") from None


async def finish_job(
    db: MemoryDatabase,
    project_id: str,
    version: str,
    job: MemoryConsolidationJob,
    outcome: str,
) -> bool:
    def finish(connection: sqlite3.Connection) -> bool:
        changed = connection.execute(
            "UPDATE memory_consolidation_jobs SET outcome=? WHERE project_id=? AND version=? "
            "AND input_sha256=? AND run_id=? AND owner_pid=? AND outcome IS NULL",
            (outcome, project_id, version, job.input_sha256, job.run_id, job.owner_pid),
        ).rowcount
        return changed == 1

    return await db.run(lambda cancelled: _change(db, finish, cancelled))
