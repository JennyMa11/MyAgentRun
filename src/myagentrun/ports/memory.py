"""Project-scoped persistence; never a model-visible database or filesystem handle."""

from typing import Protocol, runtime_checkable

from myagentrun.domain import AgentBudget, Message
from myagentrun.domain.memory import MemoryEntry, MemoryEvidence, MemorySelection
from myagentrun.domain.memory_automation import (
    MemoryAutomationPolicy,
    MemoryCandidate,
    MemoryConsolidationJob,
    MemoryPublicationAudit,
    MemoryPublicationFact,
)
from myagentrun.domain.memory_consolidation import ConsolidationInput
from myagentrun.domain.memory_history import MemoryHistoryPage, MemoryMigration


class ConsolidationDispatcher(Protocol):
    """Execute a reserved job once with its own budget and return its terminal outcome."""

    async def run(
        self, job: MemoryConsolidationJob, inputs: ConsolidationInput, budget: AgentBudget
    ) -> str: ...


class MemoryStoreError(RuntimeError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


@runtime_checkable
class MemoryStore(Protocol):
    async def create(self, entry: MemoryEntry) -> MemoryEntry: ...
    async def get(self, project_id: str, entry_id: str) -> MemoryEntry | None: ...
    async def snapshot(self, project_id: str) -> tuple[MemoryEntry, ...]: ...
    async def replace(self, expected: MemoryEntry, updated: MemoryEntry) -> MemoryEntry: ...
    async def close(self) -> None: ...


@runtime_checkable
class MemoryHistoryStore(MemoryStore, Protocol):
    async def history_enabled(self) -> bool: ...
    async def migrate_history(self) -> MemoryMigration: ...
    async def history(
        self, project_id: str, entry_id: str, *, after_sequence: int = 0, limit: int = 20
    ) -> MemoryHistoryPage: ...
    async def revision(
        self, project_id: str, entry_id: str, revision: int, proposal_sha256: str
    ) -> MemoryEntry | None: ...
    async def replace_many(
        self, changes: tuple[tuple[MemoryEntry, MemoryEntry], ...]
    ) -> tuple[MemoryEntry, ...]: ...


@runtime_checkable
class MemoryAutomationStore(MemoryHistoryStore, Protocol):
    async def automation_enabled(self) -> bool: ...
    async def migrate_automation(self) -> MemoryMigration: ...
    async def seal_candidates(
        self, project_id: str, version: str, candidates: tuple[MemoryCandidate, ...]
    ) -> int: ...
    async def pending_candidates(
        self, project_id: str, version: str
    ) -> tuple[MemoryCandidate, ...]: ...
    async def publish_fact(
        self,
        transitions: tuple[MemoryEntry, MemoryEntry, MemoryEntry, MemoryEntry],
        audit: MemoryPublicationAudit,
    ) -> bool: ...
    async def publication_for(self, entry: MemoryEntry) -> MemoryPublicationAudit | None: ...
    async def reserve_consolidation(
        self,
        project_id: str,
        version: str,
        job: MemoryConsolidationJob,
        candidates: tuple[MemoryCandidate, ...],
    ) -> bool: ...
    async def unfinished_consolidations(
        self,
        project_id: str,
        version: str,
    ) -> tuple[MemoryConsolidationJob, ...]: ...
    async def finish_consolidation(
        self,
        project_id: str,
        version: str,
        job: MemoryConsolidationJob,
        outcome: str,
    ) -> None: ...


class MemoryEvidenceError(RuntimeError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class MemoryAutomationPolicySource(Protocol):
    async def read(self) -> MemoryAutomationPolicy: ...


@runtime_checkable
class MemoryEvidenceSource(Protocol):
    async def resolve(self, evidence_id: str) -> MemoryEvidence: ...
    async def resolve_sha256(self, sha256: str) -> MemoryEvidence: ...


@runtime_checkable
class MemoryPublicationEvidenceSource(MemoryEvidenceSource, Protocol):
    async def publication_fact(
        self, evidence_id: str, field: str | None, *, authorized_root: str
    ) -> MemoryPublicationFact: ...


class MemoryView(Protocol):
    def selection_for(
        self,
        run_id: str,
        *,
        paths: tuple[str, ...] = (),
        error_type: str | None = None,
    ) -> MemorySelection | None: ...

    async def refresh(
        self,
        run_id: str,
        *,
        paths: tuple[str, ...] = (),
        error_type: str | None = None,
    ) -> MemorySelection | None:
        """Recheck the frozen candidates against current authority before exposure."""
        ...


class ProgressiveMemoryView(Protocol):
    def observe_history(self, history: tuple[Message, ...]) -> None: ...

    def messages_for(self, run_id: str) -> tuple[Message, ...]: ...
