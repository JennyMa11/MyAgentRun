"""Project-scoped SQLite memory store with explicit history and automation upgrades."""

import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from threading import Event

from myagentrun.adapters import memory_automation_sql as automation
from myagentrun.adapters import memory_schema as schema
from myagentrun.adapters.memory_database import MemoryDatabase
from myagentrun.domain.memory import (
    MAX_PROJECT_ENTRIES,
    MemoryEntry,
    MemoryStatus,
    MemoryValidationError,
)
from myagentrun.domain.memory_automation import (
    AUTOMATION_APPROVER_PREFIX,
    MAX_MEMORY_CANDIDATES,
    MemoryCandidate,
    MemoryConsolidationJob,
    MemoryPublicationAudit,
    consolidation_batch_ready,
)
from myagentrun.domain.memory_consolidation import MAX_CONSOLIDATION_ITEMS
from myagentrun.domain.memory_history import (
    MAX_HISTORY_PAGE,
    MemoryHistoryPage,
    MemoryMigration,
)
from myagentrun.domain.memory_notes import (
    check_supersession,
    parse_memory_note,
    permits_pending_supersession,
)
from myagentrun.ports.memory import MemoryStoreError


class SQLiteMemoryStore:
    """The embedding application grants one private file outside its agent workspace.

    This adapter is not an OS sandbox. Runtime integration must also isolate process
    capabilities before exposing memory to an agent. The model can only propose records.
    The optional transaction observer is a synchronous storage fault-injection boundary;
    it receives only a fixed stage name, never entry contents or private paths.
    """

    def __init__(
        self,
        database: Path,
        *,
        allowed_root: Path,
        workspace: Path,
        transaction_observer: Callable[[str], None] | None = None,
    ) -> None:
        self._db = MemoryDatabase(
            database,
            allowed_root=allowed_root,
            workspace=workspace,
            transaction_observer=transaction_observer,
        )

    async def close(self) -> None:
        await self._db.close()

    async def create(self, entry: MemoryEntry) -> MemoryEntry:
        if entry.status is not MemoryStatus.PROPOSED:
            raise MemoryStoreError("memory_transition_invalid")
        return await self._db.run(lambda cancelled: self._create(entry, cancelled))

    def _create(self, entry: MemoryEntry, cancelled: Event) -> MemoryEntry:
        try:
            self._db.checked_path()
            note = parse_memory_note(entry.content)
            if note is not None and not self._db.exists():
                raise MemoryStoreError("memory_history_required")
            schema.initialize(self._db, cancelled)
            with closing(self._db.connection()) as connection, connection:
                schema.check_schema(connection)
                if note is not None:
                    schema.require_history(connection)
                connection.execute("BEGIN IMMEDIATE")
                count = connection.execute(
                    "SELECT count(*) FROM entries WHERE project_id=?", (entry.project_id,)
                ).fetchone()[0]
                if count >= MAX_PROJECT_ENTRIES:
                    raise MemoryStoreError("memory_project_limit")
                connection.execute(
                    "INSERT INTO entries VALUES (?, ?, ?)",
                    (
                        entry.project_id,
                        entry.entry_id,
                        schema.encode(entry),
                    ),
                )
                schema.append_history(connection, None, entry)
                self._db.commit(connection, cancelled)
            self._db.after_commit()
            return entry
        except sqlite3.IntegrityError:
            raise MemoryStoreError("memory_duplicate") from None
        except sqlite3.Error:
            raise MemoryStoreError("memory_transaction_failed") from None

    async def migrate_history(self) -> MemoryMigration:
        return await self._db.run(
            lambda cancelled: schema.migrate(self._db, cancelled, schema.HISTORY_SCHEMA)
        )

    async def migrate_automation(self) -> MemoryMigration:
        return await self._db.run(
            lambda cancelled: schema.migrate(self._db, cancelled, schema.AUTOMATION_SCHEMA)
        )

    async def history_enabled(self) -> bool:
        return await self._db.run(
            lambda _: schema.version_at_least(self._db, schema.HISTORY_SCHEMA)
        )

    async def automation_enabled(self) -> bool:
        return await self._db.run(
            lambda _: schema.version_at_least(self._db, schema.AUTOMATION_SCHEMA)
        )

    async def seal_candidates(
        self, project_id: str, version: str, candidates: tuple[MemoryCandidate, ...]
    ) -> int:
        if len(candidates) > MAX_MEMORY_CANDIDATES:
            raise MemoryStoreError("memory_candidate_limit")
        if not candidates:
            return 0
        return await self._db.run(
            lambda cancelled: automation.seal_candidates(
                self._db, project_id, version, candidates, cancelled
            )
        )

    async def pending_candidates(
        self, project_id: str, version: str
    ) -> tuple[MemoryCandidate, ...]:
        return await self._db.run(
            lambda _: automation.pending_candidates(self._db, project_id, version)
        )

    async def publish_fact(
        self,
        transitions: tuple[MemoryEntry, MemoryEntry, MemoryEntry, MemoryEntry],
        audit: MemoryPublicationAudit,
    ) -> bool:
        proposed, validated, approved, committed = transitions
        for before, after in pairwise(transitions):
            before.check_replacement(after)
        if (
            (proposed.status, validated.status, approved.status, committed.status)
            != (
                MemoryStatus.PROPOSED,
                MemoryStatus.VALIDATED,
                MemoryStatus.APPROVED,
                MemoryStatus.COMMITTED,
            )
            or committed.approved_by != AUTOMATION_APPROVER_PREFIX + audit.rule_sha256
            or committed.evidence_sha256 != audit.evidence_sha256
            or parse_memory_note(committed.content) is not None
        ):
            raise MemoryStoreError("memory_publication_invalid")
        return await self._db.run(
            lambda cancelled: automation.publish_fact(self._db, transitions, audit, cancelled)
        )

    async def publication_for(self, entry: MemoryEntry) -> MemoryPublicationAudit | None:
        return await self._db.run(lambda _: automation.publication_for(self._db, entry))

    async def reserve_consolidation(
        self,
        project_id: str,
        version: str,
        job: MemoryConsolidationJob,
        candidates: tuple[MemoryCandidate, ...],
    ) -> bool:
        if (
            len(candidates) > MAX_CONSOLIDATION_ITEMS
            or len({candidate.candidate_id for candidate in candidates}) != len(candidates)
            or not consolidation_batch_ready(candidates)
        ):
            raise MemoryStoreError("memory_consolidation_trigger_invalid")

        return await automation.reserve_job(self._db, project_id, version, job, candidates)

    async def unfinished_consolidations(
        self,
        project_id: str,
        version: str,
    ) -> tuple[MemoryConsolidationJob, ...]:
        return await self._db.run(
            lambda _: automation.read_unfinished(self._db, project_id, version)
        )

    async def finish_consolidation(
        self,
        project_id: str,
        version: str,
        job: MemoryConsolidationJob,
        outcome: str,
    ) -> None:
        if outcome not in {
            "finished",
            "failed",
            "cancelled",
            "budget_exhausted",
            "interrupted",
            "reconciled",
        }:
            raise MemoryStoreError("memory_consolidation_job_invalid")

        await automation.finish_job(self._db, project_id, version, job, outcome)

    async def history(
        self, project_id: str, entry_id: str, *, after_sequence: int = 0, limit: int = 20
    ) -> MemoryHistoryPage:
        if (
            type(limit) is not int
            or not 1 <= limit <= MAX_HISTORY_PAGE
            or type(after_sequence) is not int
            or after_sequence < 0
        ):
            raise MemoryStoreError("memory_history_query_invalid")
        return await self._db.run(
            lambda _: schema.history(self._db, project_id, entry_id, after_sequence, limit)
        )

    async def revision(
        self, project_id: str, entry_id: str, revision: int, proposal_sha256: str
    ) -> MemoryEntry | None:
        if (
            type(revision) is not int
            or revision < 1
            or re.fullmatch(r"[a-f0-9]{64}", proposal_sha256) is None
        ):
            raise MemoryStoreError("memory_history_query_invalid")
        return await self._db.run(
            lambda _: schema.revision(self._db, project_id, entry_id, revision, proposal_sha256)
        )

    async def get(self, project_id: str, entry_id: str) -> MemoryEntry | None:
        return await self._db.run(lambda _: self._get(project_id, entry_id))

    def _get(self, project_id: str, entry_id: str) -> MemoryEntry | None:
        self._db.checked_path()
        if not self._db.exists():
            return None
        try:
            with closing(self._db.connection()) as connection:
                schema.check_schema(connection)
                row = connection.execute(
                    "SELECT payload FROM entries WHERE project_id=? AND entry_id=?",
                    (project_id, entry_id),
                ).fetchone()
            value = schema.decode(row[0]) if row else None
            self._db.checked_path()
            if value is not None and (value.project_id != project_id or value.entry_id != entry_id):
                raise MemoryStoreError("memory_storage_corrupt")
            return value
        except sqlite3.Error:
            raise MemoryStoreError("memory_storage_corrupt") from None

    async def snapshot(self, project_id: str) -> tuple[MemoryEntry, ...]:
        return await self._db.run(lambda _: self._snapshot(project_id))

    def _snapshot(self, project_id: str) -> tuple[MemoryEntry, ...]:
        self._db.checked_path()
        if not self._db.exists():
            return ()
        try:
            with closing(self._db.connection()) as connection:
                schema.check_schema(connection)
                rows = connection.execute(
                    "SELECT entry_id, payload FROM entries WHERE project_id=? "
                    "ORDER BY entry_id LIMIT ?",
                    (project_id, MAX_PROJECT_ENTRIES + 1),
                ).fetchall()
            if len(rows) > MAX_PROJECT_ENTRIES:
                raise MemoryStoreError("memory_project_limit")
            entries = tuple(schema.decode(row[1]) for row in rows)
            self._db.checked_path()
            if any(
                entry.project_id != project_id or entry.entry_id != row[0]
                for entry, row in zip(entries, rows, strict=True)
            ):
                raise MemoryStoreError("memory_storage_corrupt")
            return entries
        except sqlite3.Error:
            raise MemoryStoreError("memory_storage_corrupt") from None

    async def replace(self, expected: MemoryEntry, updated: MemoryEntry) -> MemoryEntry:
        expected.check_replacement(updated)
        note = parse_memory_note(updated.content)
        if updated.status is MemoryStatus.SUPERSEDED or (
            updated.status is MemoryStatus.COMMITTED and note is not None and note.supersedes
        ):
            raise MemoryStoreError("memory_atomic_replacement_required")
        return await self._db.run(lambda cancelled: self._replace(expected, updated, cancelled))

    def _replace(
        self, expected: MemoryEntry, updated: MemoryEntry, cancelled: Event
    ) -> MemoryEntry:
        self._db.checked_path()
        if not self._db.exists():
            raise MemoryStoreError("memory_not_found")
        try:
            with closing(self._db.connection()) as connection, connection:
                schema.check_schema(connection)
                if parse_memory_note(updated.content) is not None:
                    schema.require_history(connection)
                connection.execute("BEGIN IMMEDIATE")
                if updated.status in schema.VERIFIED:
                    # The service's preliminary check is useful feedback, but
                    # the directory lease serializes snapshots and publication
                    # across separate instances and processes.
                    rows = connection.execute(
                        "SELECT payload FROM entries WHERE project_id=? AND entry_id<>? LIMIT ?",
                        (updated.project_id, updated.entry_id, MAX_PROJECT_ENTRIES + 1),
                    ).fetchall()
                    if len(rows) > MAX_PROJECT_ENTRIES:
                        raise MemoryStoreError("memory_project_limit")
                    for row in rows:
                        other = schema.decode(row[0])
                        if (
                            other.applicable_version == updated.applicable_version
                            and other.topic == updated.topic
                            and other.status in schema.VERIFIED
                            and other.content_sha256 != updated.content_sha256
                            and not permits_pending_supersession(updated, other)
                        ):
                            raise MemoryStoreError("memory_topic_conflict")
                changed = connection.execute(
                    "UPDATE entries SET payload=? WHERE project_id=? AND entry_id=? AND payload=?",
                    (
                        schema.encode(updated),
                        expected.project_id,
                        expected.entry_id,
                        schema.encode(expected),
                    ),
                )
                if changed.rowcount != 1:
                    current = connection.execute(
                        "SELECT payload FROM entries WHERE project_id=? AND entry_id=?",
                        (expected.project_id, expected.entry_id),
                    ).fetchone()
                    if not (
                        expected.status is MemoryStatus.APPROVED
                        and updated.status is MemoryStatus.COMMITTED
                        and current is not None
                        and current[0] == schema.encode(updated)
                    ):
                        raise MemoryStoreError("memory_revision_stale")
                if changed.rowcount == 1 and expected != updated:
                    schema.append_history(connection, expected, updated)
                self._db.commit(connection, cancelled)
            self._db.after_commit()
            return updated
        except sqlite3.Error:
            raise MemoryStoreError("memory_transaction_failed") from None

    async def replace_many(
        self, changes: tuple[tuple[MemoryEntry, MemoryEntry], ...]
    ) -> tuple[MemoryEntry, ...]:
        try:
            check_supersession(changes)
        except MemoryValidationError as exc:
            raise MemoryStoreError(exc.code) from None
        return await self._db.run(lambda cancelled: self._replace_many(changes, cancelled))

    def _replace_many(
        self, changes: tuple[tuple[MemoryEntry, MemoryEntry], ...], cancelled: Event
    ) -> tuple[MemoryEntry, ...]:
        try:
            with closing(self._db.connection()) as connection, connection:
                schema.require_history(connection)
                connection.execute("BEGIN IMMEDIATE")
                current = [
                    connection.execute(
                        "SELECT payload FROM entries WHERE project_id=? AND entry_id=?",
                        (before.project_id, before.entry_id),
                    ).fetchone()
                    for before, _ in changes
                ]
                if all(
                    row is not None and row[0] == schema.encode(after)
                    for row, (_, after) in zip(current, changes, strict=True)
                ):
                    return tuple(after for _, after in changes)
                if not all(
                    row is not None and row[0] == schema.encode(before)
                    for row, (before, _) in zip(current, changes, strict=True)
                ):
                    raise MemoryStoreError("memory_revision_stale")
                for before, after in changes:
                    connection.execute(
                        "UPDATE entries SET payload=? WHERE project_id=? AND entry_id=?",
                        (schema.encode(after), before.project_id, before.entry_id),
                    )
                    schema.append_history(connection, before, after)
                final = tuple(after for _, after in changes)
                committed = next(entry for entry in final if entry.status is MemoryStatus.COMMITTED)
                rows = connection.execute(
                    "SELECT payload FROM entries WHERE project_id=? LIMIT ?",
                    (committed.project_id, MAX_PROJECT_ENTRIES + 1),
                ).fetchall()
                if len(rows) > MAX_PROJECT_ENTRIES:
                    raise MemoryStoreError("memory_project_limit")
                if any(
                    other.entry_id != committed.entry_id
                    and other.applicable_version == committed.applicable_version
                    and other.topic == committed.topic
                    and other.status in schema.VERIFIED
                    and other.content_sha256 != committed.content_sha256
                    for other in (schema.decode(row[0]) for row in rows)
                ):
                    raise MemoryStoreError("memory_topic_conflict")
                self._db.commit(connection, cancelled)
            self._db.after_commit()
            return final
        except sqlite3.Error:
            raise MemoryStoreError("memory_transaction_failed") from None
