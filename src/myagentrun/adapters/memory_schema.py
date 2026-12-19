"""Memory entry codec, schema validation, migrations and revision history."""

import sqlite3
from contextlib import closing
from dataclasses import asdict
from threading import Event

from pydantic import BaseModel, ConfigDict, ValidationError

from myagentrun.adapters.memory_database import MemoryDatabase
from myagentrun.domain.memory import (
    MAX_PROJECT_ENTRIES,
    MemoryEntry,
    MemoryKind,
    MemoryStatus,
    MemoryValidationError,
)
from myagentrun.domain.memory_history import (
    MemoryHistoryPage,
    MemoryHistoryRecord,
    MemoryMigration,
)
from myagentrun.ports.memory import MemoryStoreError

_APPLICATION_ID = 0x4D44534D
_SCHEMA_VERSION = 1
HISTORY_SCHEMA = 2
AUTOMATION_SCHEMA = 3
VERIFIED = frozenset({MemoryStatus.VALIDATED, MemoryStatus.APPROVED, MemoryStatus.COMMITTED})


class _StoredEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    entry_id: str
    project_id: str
    kind: MemoryKind
    topic: str
    content: str
    source_run_id: str
    applicable_version: str
    paths: tuple[str, ...]
    error_type: str | None
    schema_version: str
    revision: int
    status: MemoryStatus
    evidence_sha256: str | None
    validation_sha256: str | None
    approved_by: str | None
    approved_at: str | None
    approved_revision: int | None
    approval_sha256: str | None


def encode(entry: MemoryEntry) -> str:
    return _StoredEntry.model_validate(asdict(entry)).model_dump_json()


def decode(raw: object) -> MemoryEntry:
    if not isinstance(raw, str):
        raise MemoryStoreError("memory_storage_corrupt")
    try:
        return MemoryEntry(**_StoredEntry.model_validate_json(raw).model_dump())
    except (ValidationError, MemoryValidationError):
        raise MemoryStoreError("memory_storage_corrupt") from None


def check_schema(connection: sqlite3.Connection) -> None:
    application = connection.execute("PRAGMA application_id").fetchone()[0]
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if application != _APPLICATION_ID or version not in {
        _SCHEMA_VERSION,
        HISTORY_SCHEMA,
        AUTOMATION_SCHEMA,
    }:
        raise MemoryStoreError("memory_schema_unsupported")
    if version >= HISTORY_SCHEMA:
        try:
            connection.execute(
                "SELECT sequence,project_id,entry_id,revision,proposal_sha256,status,"
                "operation,before_payload,after_payload FROM memory_history LIMIT 0"
            )
            if version == AUTOMATION_SCHEMA:
                connection.execute(
                    "SELECT sequence,project_id,version,candidate_id,source_run_id,"
                    "topic,payload,processed FROM memory_candidates LIMIT 0"
                )
                connection.execute(
                    "SELECT project_id,version,input_sha256,run_id,owner_pid,outcome "
                    "FROM memory_consolidation_jobs LIMIT 0"
                )
                connection.execute(
                    "SELECT project_id,entry_id,revision,rule_id,rule_version,"
                    "rule_sha256,evidence_sha256 "
                    "FROM memory_publications LIMIT 0"
                )
        except sqlite3.Error:
            raise MemoryStoreError("memory_storage_corrupt") from None


def initialize(db: MemoryDatabase, cancelled: Event) -> None:
    if db.read_database() is not None:
        return
    with closing(sqlite3.connect(":memory:")) as connection, connection:
        connection.execute("PRAGMA temp_store = MEMORY")
        connection.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
        connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        connection.execute(
            "CREATE TABLE entries (project_id TEXT NOT NULL, entry_id TEXT NOT NULL, "
            "payload TEXT NOT NULL, PRIMARY KEY(project_id, entry_id))"
        )
        db.commit(connection, cancelled, stage="before_initialize_publish", exclusive=True)


def create_history_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        "CREATE TABLE memory_history (sequence INTEGER PRIMARY KEY AUTOINCREMENT, "
        "project_id TEXT NOT NULL, entry_id TEXT NOT NULL, revision INTEGER NOT NULL, "
        "proposal_sha256 TEXT NOT NULL, status TEXT NOT NULL, operation TEXT NOT NULL, "
        "before_payload TEXT, after_payload TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE INDEX memory_history_entry ON memory_history(project_id,entry_id,sequence)"
    )
    connection.execute(
        "CREATE INDEX memory_history_revision ON "
        "memory_history(project_id,entry_id,revision,proposal_sha256,status)"
    )


def require_history(connection: sqlite3.Connection) -> None:
    check_schema(connection)
    if connection.execute("PRAGMA user_version").fetchone()[0] < HISTORY_SCHEMA:
        raise MemoryStoreError("memory_history_required")


def create_automation_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        "CREATE TABLE memory_candidates (sequence INTEGER PRIMARY KEY AUTOINCREMENT,"
        "project_id TEXT NOT NULL, version TEXT NOT NULL, candidate_id TEXT NOT NULL,"
        "source_run_id TEXT NOT NULL, topic TEXT NOT NULL, payload TEXT NOT NULL,"
        "processed INTEGER NOT NULL DEFAULT 0, UNIQUE(project_id,version,candidate_id))"
    )
    connection.execute(
        "CREATE TABLE memory_consolidation_jobs (project_id TEXT NOT NULL,"
        "version TEXT NOT NULL, input_sha256 TEXT NOT NULL, run_id TEXT NOT NULL,"
        "owner_pid INTEGER NOT NULL, outcome TEXT,"
        "PRIMARY KEY(project_id,version,input_sha256))"
    )
    connection.execute(
        "CREATE TABLE memory_publications (project_id TEXT NOT NULL, entry_id TEXT NOT NULL,"
        "revision INTEGER NOT NULL, rule_id TEXT NOT NULL, rule_version INTEGER NOT NULL,"
        "rule_sha256 TEXT NOT NULL, evidence_sha256 TEXT NOT NULL,"
        "PRIMARY KEY(project_id,entry_id,revision))"
    )


def append_history(
    connection: sqlite3.Connection,
    before: MemoryEntry | None,
    after: MemoryEntry,
    *,
    operation: str | None = None,
) -> None:
    if connection.execute("PRAGMA user_version").fetchone()[0] < HISTORY_SCHEMA:
        return
    if operation is None:
        operation = (
            "created"
            if before is None
            else "revised"
            if before.revision != after.revision
            else after.status.value
        )
    connection.execute(
        "INSERT INTO memory_history(project_id,entry_id,revision,proposal_sha256,status,"
        "operation,before_payload,after_payload) VALUES(?,?,?,?,?,?,?,?)",
        (
            after.project_id,
            after.entry_id,
            after.revision,
            after.proposal_sha256,
            after.status.value,
            operation,
            encode(before) if before is not None else None,
            encode(after),
        ),
    )


def migrate(db: MemoryDatabase, cancelled: Event, target: int) -> MemoryMigration:
    data = db.read_database()
    try:
        with closing(sqlite3.connect(":memory:")) as connection, connection:
            connection.execute("PRAGMA temp_store=MEMORY")
            version: int | None = None
            if data is not None:
                connection.deserialize(data)
                check_schema(connection)
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version >= target:
                    return MemoryMigration(changed=False, from_version=version, to_version=version)
            else:
                connection.execute(f"PRAGMA application_id={_APPLICATION_ID}")
                connection.execute(
                    "CREATE TABLE entries (project_id TEXT NOT NULL, "
                    "entry_id TEXT NOT NULL, payload TEXT NOT NULL, "
                    "PRIMARY KEY(project_id,entry_id))"
                )
            rows = connection.execute(
                "SELECT project_id,entry_id,payload FROM entries ORDER BY project_id,entry_id"
            ).fetchall()
            counts: dict[str, int] = {}
            entries: list[MemoryEntry] = []
            for project_id, entry_id, payload in rows:
                entry = decode(payload)
                if (entry.project_id, entry.entry_id) != (project_id, entry_id):
                    raise MemoryStoreError("memory_storage_corrupt")
                counts[project_id] = counts.get(project_id, 0) + 1
                if counts[project_id] > MAX_PROJECT_ENTRIES:
                    raise MemoryStoreError("memory_project_limit")
                entries.append(entry)
            backup_name, digest = db.backup(data) if data is not None else (None, None)
            connection.execute(f"PRAGMA user_version={target}")
            if version is None or version < HISTORY_SCHEMA:
                create_history_schema(connection)
                for entry in entries:
                    append_history(connection, None, entry, operation="migration_snapshot")
            if target == AUTOMATION_SCHEMA:
                create_automation_schema(connection)
            db.commit(
                connection, cancelled, stage="before_migration_publish", exclusive=data is None
            )
        db.after_commit()
        return MemoryMigration(
            changed=True,
            from_version=version,
            to_version=target,
            backup_name=backup_name,
            backup_sha256=digest,
        )
    except sqlite3.Error:
        raise MemoryStoreError("memory_transaction_failed") from None


def version_at_least(db: MemoryDatabase, minimum: int) -> bool:
    if not db.exists():
        return False
    try:
        with closing(db.connection()) as connection:
            check_schema(connection)
            return int(connection.execute("PRAGMA user_version").fetchone()[0]) >= minimum
    except sqlite3.Error:
        raise MemoryStoreError("memory_storage_corrupt") from None


def require_automation(connection: sqlite3.Connection) -> None:
    check_schema(connection)
    if connection.execute("PRAGMA user_version").fetchone()[0] != AUTOMATION_SCHEMA:
        raise MemoryStoreError("memory_automation_migration_required")


def history(
    db: MemoryDatabase, project_id: str, entry_id: str, after_sequence: int, limit: int
) -> MemoryHistoryPage:
    try:
        with closing(db.connection()) as connection:
            require_history(connection)
            rows = connection.execute(
                "SELECT sequence,operation,before_payload,after_payload FROM memory_history "
                "WHERE project_id=? AND entry_id=? AND sequence>? ORDER BY sequence LIMIT ?",
                (project_id, entry_id, after_sequence, limit + 1),
            ).fetchall()
        records: list[MemoryHistoryRecord] = []
        for sequence, operation, before, after in rows[:limit]:
            entry = decode(after)
            previous = decode(before) if before is not None else None
            if (entry.project_id, entry.entry_id) != (project_id, entry_id) or (
                previous is not None
                and (previous.project_id, previous.entry_id) != (project_id, entry_id)
            ):
                raise MemoryStoreError("memory_storage_corrupt")
            records.append(MemoryHistoryRecord(sequence, operation, previous, entry))
        return MemoryHistoryPage(
            tuple(records), records[-1].sequence if len(rows) > limit else None
        )
    except sqlite3.Error:
        raise MemoryStoreError("memory_storage_corrupt") from None


def revision(
    db: MemoryDatabase, project_id: str, entry_id: str, revision: int, proposal_sha256: str
) -> MemoryEntry | None:
    try:
        with closing(db.connection()) as connection:
            require_history(connection)
            row = connection.execute(
                "SELECT after_payload FROM memory_history WHERE project_id=? AND entry_id=? "
                "AND revision=? AND proposal_sha256=? AND status='committed' "
                "ORDER BY sequence DESC LIMIT 1",
                (project_id, entry_id, revision, proposal_sha256),
            ).fetchone()
        if row is None:
            return None
        entry = decode(row[0])
        if (entry.project_id, entry.entry_id, entry.revision, entry.proposal_sha256) != (
            project_id,
            entry_id,
            revision,
            proposal_sha256,
        ) or entry.status is not MemoryStatus.COMMITTED:
            raise MemoryStoreError("memory_storage_corrupt")
        return entry
    except sqlite3.Error:
        raise MemoryStoreError("memory_storage_corrupt") from None
