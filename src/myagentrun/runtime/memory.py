"""Project-scoped Memory lifecycle, evidence checks and proposal capability."""

import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from myagentrun.domain import (
    JsonValue,
    Message,
    ModelRequest,
    Role,
    ToolCall,
    ToolDefinition,
    ToolObservation,
    redact_text,
)
from myagentrun.domain.extensions import HookView
from myagentrun.domain.memory import (
    MAX_MEMORY_BYTES,
    MAX_MEMORY_ERROR_CHARS,
    MAX_MEMORY_PATH_CHARS,
    MAX_MEMORY_PATHS,
    MemoryConfig,
    MemoryEntry,
    MemoryKind,
    MemoryOmission,
    MemorySelection,
    MemoryStatus,
    MemoryValidationError,
    select_memory,
)
from myagentrun.domain.memory_automation import is_automatically_published
from myagentrun.domain.memory_content import MemoryContentPolicy
from myagentrun.domain.memory_history import MemoryHistoryPage, MemoryMigration
from myagentrun.domain.memory_notes import (
    MemoryNote,
    MemoryNoteSource,
    parse_memory_note,
    permits_pending_supersession,
    validate_note_evidence,
)
from myagentrun.ports import EventSink
from myagentrun.ports.memory import (
    MemoryAutomationStore,
    MemoryEvidenceError,
    MemoryEvidenceSource,
    MemoryHistoryStore,
    MemoryStore,
    MemoryStoreError,
)
from myagentrun.runtime.memory_reading import ProgressiveMemoryReader
from myagentrun.tools.runtime import ToolError, schema_for


class MemoryService:
    """The embedding application supplies scope and brackets the entire run.

    Only explicit tool execution may call propose. Terminal notifications never
    create or promote records. The composition root owns the full run bracket.
    """

    def __init__(  # noqa: PLR0913 - explicit storage, scope, evidence and output policy
        self,
        store: MemoryStore,
        *,
        project_id: str,
        applicable_version: str,
        evidence: MemoryEvidenceSource | None = None,
        forbidden_content_sha256: tuple[str, ...] = (),
        detailed_tool_feedback: bool = True,
        config: MemoryConfig | None = None,
        events: EventSink | None = None,
    ) -> None:
        self._store = store
        self._project_id = project_id
        self._version = applicable_version
        self._active_run: str | None = None
        self._maintaining = False
        self._evidence = evidence
        self.verify_automated_publication: Callable[[MemoryEntry], Awaitable[None]] | None = None
        self._run_token: object | None = None
        self._snapshot: tuple[MemoryEntry, ...] | None = None
        self._query: tuple[tuple[str, ...], str | None] | None = None
        self._selection: MemorySelection | None = None
        self._base_policy = MemoryContentPolicy(forbidden_content_sha256)
        self._forbidden_content_sha256 = tuple(forbidden_content_sha256)
        self._run_policy: MemoryContentPolicy | None = None
        self._entry_policies: dict[str, MemoryContentPolicy] = {}
        self._detailed_feedback = detailed_tool_feedback
        self.reader: ProgressiveMemoryReader | None = None
        if config is not None and config.retrieval_mode == "progressive_v2":
            if config.project_id != project_id or config.applicable_version != applicable_version:
                raise MemoryValidationError("memory_config_invalid")
            self.reader = ProgressiveMemoryReader(
                store,
                project_id=project_id,
                applicable_version=applicable_version,
                validate_source=self.check_source,
                check_content=self.check_content,
                index_token_limit=config.index_token_limit,
                search_token_limit=config.search_token_limit,
                read_token_limit=config.read_token_limit,
                events=events,
                forbidden_content_sha256=forbidden_content_sha256,
                selector=config.retrieval_selector,
            )
            # Checked here rather than only in the composition root: the operator
            # CLI also builds this service, and an unusable limit must fail at
            # construction on every entry point, not on the first model step.
            self.reader.validate_output_limits()

    @property
    def forbidden_content_sha256(self) -> tuple[str, ...]:
        return self._forbidden_content_sha256

    def begin_run(self, run_id: str, *, task: str | None = None) -> None:
        if self._active_run is not None:
            raise ToolError("memory_run_active", "memory_run_active")
        if self._maintaining:
            raise ToolError("memory_maintenance_active", "memory_maintenance_active")
        policy = self._base_policy.copy()
        if task is not None:
            policy.observe((Message(Role.USER, task),))
        if self.reader is not None:
            self.reader.begin_run(run_id)
        self._active_run = run_id
        self._run_token = object()
        self._run_policy = policy

    def end_run(self, run_id: str) -> None:
        if self._active_run != run_id:
            raise ToolError("memory_run_mismatch", "memory_run_mismatch")
        if self.reader is not None:
            self.reader.end_run(run_id)
        self._active_run = None
        self._run_token = None
        self._snapshot = None
        self._selection = None
        self._query = None
        self._run_policy = None

    def observe_context(self, run_id: str, messages: tuple[Message, ...]) -> None:
        if self._active_run != run_id or self._run_policy is None:
            raise ToolError("memory_run_mismatch", "memory_run_mismatch")
        self._run_policy.observe(messages)

    async def before_model(self, request: ModelRequest, view: HookView) -> ModelRequest:
        if self.reader is not None:
            request = self.reader.sanitize_request(request)
        self.observe_context(view.run_id, (*view.messages, *request.messages))
        messages: list[Message] = []
        for message in request.messages:
            content = self._model_value(message.content)
            assert isinstance(content, str)
            calls = []
            for call in message.tool_calls:
                arguments = self._model_value(call.arguments)
                assert isinstance(arguments, dict)
                calls.append(replace(call, arguments=arguments))
            reasoning = self._model_value(message.reasoning_content)
            assert reasoning is None or isinstance(reasoning, str)
            safe = replace(
                message, content=content, tool_calls=tuple(calls), reasoning_content=reasoning
            )
            if safe != message and message.role in (Role.SYSTEM, Role.USER):
                raise ToolError("memory_forbidden_content", "memory_forbidden_content")
            messages.append(safe)
        # This is a derived request view. The factual history and call identities
        # remain intact, including the tool response paired with a rejected call.
        return replace(request, messages=tuple(messages))

    async def before_tool(self, call: ToolCall, view: HookView) -> ToolCall:
        if self.reader is not None and call.name == "search_memory":
            if self._active_run != view.run_id:
                raise ToolError("memory_run_mismatch", "memory_run_mismatch")
            values = [
                value
                for key in ("query", "error_type")
                if isinstance((value := call.arguments.get(key)), str)
            ]
            paths = call.arguments.get("paths")
            if isinstance(paths, list):
                values.extend(value for value in paths[:MAX_MEMORY_PATHS] if isinstance(value, str))
            self.reader.validate_query_values(tuple(values))
        return call

    def _model_value(self, value: JsonValue) -> JsonValue:
        if isinstance(value, dict):
            return {key: self._model_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._model_value(item) for item in value]
        if not isinstance(value, str):
            return value
        try:
            self._base_policy.check(value)
        except MemoryValidationError as exc:
            if exc.code == "memory_forbidden_content":
                return "[REDACTED]"
            raise ToolError(exc.code, exc.code) from None
        try:
            decoded: JsonValue = json.loads(value)
        except (ValueError, RecursionError):
            return value
        if isinstance(decoded, (dict, list)):
            safe = self._model_value(decoded)
            if safe != decoded:
                value = json.dumps(safe, sort_keys=True)
        return value

    async def after_tool(self, observation: ToolObservation, view: HookView) -> None:
        if self.reader is not None:
            if self._active_run != view.run_id:
                raise ToolError("memory_run_mismatch", "memory_run_mismatch")
            self.reader.observe(observation)
            await self.reader.publish_observation(
                observation, run_id=view.run_id, step_id=view.step_id
            )
        # Observe before the next call in the same response, without including
        # model-authored arguments or variable wall-clock telemetry as raw output.
        payload: dict[str, JsonValue] = {
            "status": observation.status.value,
            "result": observation.result,
        }
        if observation.summary:
            payload["summary"] = observation.summary
        if self._detailed_feedback:
            payload.update(
                truncated=observation.truncated,
                retryable=observation.retryable,
                artifacts=list(observation.artifacts),
            )
        if observation.error is not None:
            payload["error"] = {
                "code": observation.error.code,
                "message": observation.error.message,
                "details": observation.error.details,
            }
        self.observe_context(
            view.run_id,
            (
                Message(
                    Role.TOOL,
                    json.dumps(payload, sort_keys=True),
                    name=observation.tool_name,
                    tool_call_id=observation.call_id,
                ),
            ),
        )

    def _check_content(self, entry: MemoryEntry, *, content: str | None = None) -> None:
        body = entry.content if content is None else content
        self._base_policy.check(body)
        policy = self._entry_policies.get(entry.entry_id)
        if policy is not None:
            policy.check(body)
        note = parse_memory_note(body)
        if note is not None:
            self.check_note_content(note)
            if policy is not None:
                for value in (note.trigger, note.rule, note.verification, *note.exceptions):
                    policy.check(value)

    def check_note_content(self, note: MemoryNote) -> None:
        """Pure boundary policy: safe to invoke during schema validation, before private I/O."""
        values = [note.to_content(), note.trigger, note.rule, note.verification, *note.exceptions]
        for source in note.sources:
            values.extend(
                (
                    source.entry_id,
                    source.source_run_id,
                    source.proposal_sha256,
                    source.evidence_sha256,
                )
            )
        for value in values:
            self._base_policy.check(value)

    def check_content(self, entry: MemoryEntry) -> None:
        """Apply the same content policy to all derived Memory readers."""
        self._check_content(entry)
        for value in (entry.topic, *entry.paths, entry.error_type or "", entry.source_run_id):
            self._base_policy.check(value)

    def check_consolidation_material(self, value: str) -> None:
        """Pure registered-material check before operator input becomes a tool fact."""
        self._base_policy.check(value)
        if redact_text(value) != value:
            raise MemoryValidationError("memory_sensitive_content")

    async def consolidation_sources(
        self, run_id: str, sources: tuple[MemoryNoteSource, ...]
    ) -> tuple[MemoryEntry, ...]:
        """Exact current, authorized source snapshots for one exclusive maintenance run."""
        if self._active_run != run_id:
            raise ToolError("memory_run_mismatch", "memory_run_mismatch")
        await self._history_store()
        entries = []
        for source in sources:
            entry = await self._entry(source.entry_id, source.revision)
            if (
                entry.status is not MemoryStatus.COMMITTED
                or MemoryNoteSource.from_entry(entry) != source
            ):
                raise ToolError("memory_note_source_unavailable", "memory_note_source_unavailable")
            self.check_content(entry)
            await self._fresh_source(entry)
            entries.append(entry)
        return tuple(entries)

    async def consolidation_candidates(self, run_id: str) -> tuple[MemoryEntry, ...]:
        """Read back durable candidates within the same authorized run, without retrying a write."""
        if self._active_run != run_id:
            raise ToolError("memory_run_mismatch", "memory_run_mismatch")
        return await self._consolidation_entries(run_id)

    async def _consolidation_entries(self, run_id: str) -> tuple[MemoryEntry, ...]:
        entries = tuple(
            entry
            for entry in await self._store.snapshot(self._project_id)
            if entry.source_run_id == run_id and entry.applicable_version == self._version
        )
        for entry in entries:
            self.check_content(entry)
        return entries

    async def review_consolidation(self, run_id: str) -> tuple[MemoryEntry, ...]:
        async with self._outside_run():
            return await self._consolidation_entries(run_id)

    async def check_source(self, entry: MemoryEntry) -> None:
        """Validate a hash-bound source without exposing its private material."""
        await self._fresh_source(entry)

    def selection_for(
        self, run_id: str, *, paths: tuple[str, ...] = (), error_type: str | None = None
    ) -> MemorySelection | None:
        query = (tuple(sorted(set(paths))), error_type)
        if self._active_run != run_id or query != self._query:
            return None
        return self._selection

    def _selected_query(
        self, run_id: str, paths: tuple[str, ...], error_type: str | None
    ) -> tuple[tuple[str, ...], str | None] | None:
        query = (tuple(sorted(set(paths))), error_type)
        if self._active_run != run_id or query != self._query:
            return None
        return query

    async def refresh(
        self, run_id: str, *, paths: tuple[str, ...] = (), error_type: str | None = None
    ) -> MemorySelection | None:
        """Recheck current authority so a revoked record leaves the next request.

        The candidate set stays frozen for the run: records added after the first
        retrieval are not pulled in here. What changes is that "frozen" no longer
        means "still committed" — a record another maintainer revised, rejected or
        superseded stops being exposed, and the run keeps its own snapshot only for
        identity comparison.
        """
        query = self._selected_query(run_id, paths, error_type)
        selection = self._selection
        if query is None or selection is None:
            return None
        token = self._run_token
        try:
            current = await self._store.snapshot(self._project_id)
            by_id = {entry.entry_id: entry for entry in current}
            usable: list[MemoryEntry] = []
            omissions = list(selection.omissions)
            for entry in selection.entries:
                if by_id.get(entry.entry_id) != entry:
                    if not is_automatically_published(entry):
                        omissions.append(MemoryOmission(entry.entry_id, "memory_not_available"))
                    continue
                try:
                    await self._fresh_source(entry)
                except (ToolError, MemoryEvidenceError, MemoryValidationError) as exc:
                    if not is_automatically_published(entry):
                        omissions.append(MemoryOmission(entry.entry_id, exc.code))
                else:
                    usable.append(entry)
            if self._run_token is not token or self._active_run != run_id:
                raise ToolError("memory_run_mismatch", "memory_run_mismatch")
            refreshed = MemorySelection(
                tuple(usable),
                tuple(sorted(omissions, key=lambda item: (item.entry_id, item.reason))),
            )
            if self._query != query:
                # Another call replaced the selection while this recheck was in
                # flight.  Its result is newer; do not overwrite it and do not claim
                # a selection for a query this run no longer holds.
                return self._selection
            self._selection = refreshed
            return refreshed
        except (MemoryValidationError, MemoryStoreError) as exc:
            raise ToolError(exc.code, exc.code) from None

    async def retrieve(
        self, run_id: str, *, paths: tuple[str, ...] = (), error_type: str | None = None
    ) -> MemorySelection:
        if self._active_run != run_id:
            raise ToolError("memory_run_mismatch", "memory_run_mismatch")
        token = self._run_token
        try:
            staged = self._snapshot
            if staged is None:
                staged = current = await self._store.snapshot(self._project_id)
            else:
                # "Frozen" bounds which candidates this run may consider; it never
                # means "still authoritative".  A query change re-selects from the
                # frozen set, so without this recheck a record revoked by another
                # maintainer came back into the request on exactly that step.
                current = await self._store.snapshot(self._project_id)
            current_by_id = {entry.entry_id: entry for entry in current}
            snapshot = tuple(
                entry for entry in staged if current_by_id.get(entry.entry_id) == entry
            )
            visible = []
            for entry in snapshot:
                if is_automatically_published(entry):
                    try:
                        await self._fresh_source(entry)
                    except (ToolError, MemoryEvidenceError, MemoryValidationError):
                        continue
                visible.append(entry)
            selected = select_memory(
                tuple(visible),
                project_id=self._project_id,
                applicable_version=self._version,
                paths=paths,
                error_type=error_type,
            )
            revoked = tuple(
                MemoryOmission(entry.entry_id, "memory_not_available")
                for entry in staged
                if current_by_id.get(entry.entry_id) != entry
                and not is_automatically_published(entry)
            )
            usable: list[MemoryEntry] = []
            omissions = [*selected.omissions, *revoked]
            for entry in selected.entries:
                try:
                    await self._fresh_source(entry)
                except (ToolError, MemoryEvidenceError, MemoryValidationError) as exc:
                    if not is_automatically_published(entry):
                        omissions.append(MemoryOmission(entry.entry_id, exc.code))
                else:
                    usable.append(entry)
            if self._run_token is not token or self._active_run != run_id:
                raise ToolError("memory_run_mismatch", "memory_run_mismatch")
            self._snapshot = snapshot
            self._query = (tuple(sorted(set(paths))), error_type)
            self._selection = MemorySelection(
                tuple(usable),
                tuple(sorted(omissions, key=lambda item: (item.entry_id, item.reason))),
            )
            return self._selection
        except (MemoryValidationError, MemoryStoreError) as exc:
            raise ToolError(exc.code, exc.code) from None

    @asynccontextmanager
    async def _outside_run(self) -> AsyncIterator[None]:
        if self._active_run is not None:
            raise ToolError("memory_run_active", "memory_run_active")
        if self._maintaining:
            raise ToolError("memory_maintenance_active", "memory_maintenance_active")
        self._maintaining = True
        try:
            yield
        except (MemoryValidationError, MemoryStoreError, MemoryEvidenceError) as exc:
            raise ToolError(exc.code, exc.code) from None
        finally:
            self._maintaining = False

    async def _entry(self, entry_id: str, revision: int | None = None) -> MemoryEntry:
        entry = await self._store.get(self._project_id, entry_id)
        if entry is None:
            raise ToolError("memory_not_found", "memory_not_found")
        if entry.applicable_version != self._version:
            raise ToolError("memory_version_mismatch", "memory_version_mismatch")
        if revision is not None and revision != entry.revision:
            raise ToolError("memory_revision_stale", "memory_revision_stale")
        return entry

    async def review(self, entry_id: str) -> MemoryEntry:
        async with self._outside_run():
            return await self._entry(entry_id)

    async def revise(self, entry_id: str, *, expected_revision: int, content: str) -> MemoryEntry:
        async with self._outside_run():
            entry = await self._entry(entry_id, expected_revision)
            if (
                parse_memory_note(content) is not None
                or parse_memory_note(entry.content) is not None
            ):
                raise ToolError("memory_note_tool_required", "memory_note_tool_required")
            self._check_content(entry, content=content)
            return await self._store.replace(
                entry, entry.revise(content=content, expected_revision=expected_revision)
            )

    async def reject(self, entry_id: str, *, expected_revision: int) -> MemoryEntry:
        async with self._outside_run():
            entry = await self._entry(entry_id, expected_revision)
            rejected = entry.reject(expected_revision=expected_revision)
            return entry if rejected == entry else await self._store.replace(entry, rejected)

    async def validate(
        self,
        entry_id: str,
        *,
        expected_revision: int,
        evidence_id: str,
        expected_evidence_sha256: str | None = None,
    ) -> MemoryEntry:
        async with self._outside_run():
            entry = await self._entry(entry_id, expected_revision)
            if entry.status is not MemoryStatus.PROPOSED:
                raise ToolError("memory_transition_invalid", "memory_transition_invalid")
            if self._evidence is None:
                raise ToolError("memory_evidence_unavailable", "memory_evidence_unavailable")
            self._check_content(entry)
            evidence = await self._evidence.resolve(evidence_id)
            if expected_evidence_sha256 is not None and evidence.sha256 != expected_evidence_sha256:
                raise ToolError("memory_evidence_changed", "memory_evidence_changed")
            await self._check_note_sources(entry)
            validated = validate_note_evidence(entry, evidence)
            await self._no_conflict(validated)
            return await self._store.replace(entry, validated)

    async def pending_review(self, *, after_entry_id: str, limit: int) -> tuple[MemoryEntry, ...]:
        async with self._outside_run():
            rows = await self._store.snapshot(self._project_id)
            pending = sorted(
                (
                    entry
                    for entry in rows
                    if entry.applicable_version == self._version
                    and entry.entry_id > after_entry_id
                    and entry.status
                    in {
                        MemoryStatus.PROPOSED,
                        MemoryStatus.VALIDATED,
                        MemoryStatus.APPROVED,
                    }
                ),
                key=lambda entry: entry.entry_id,
            )
            for entry in pending[:limit]:
                self.check_content(entry)
            return tuple(pending[:limit])

    async def confirm_pending(  # noqa: PLR0913 - explicit per-item approval bindings
        self,
        entry_id: str,
        *,
        expected_revision: int,
        content_sha256: str,
        evidence_id: str,
        evidence_sha256: str,
        approver: str,
        approved_at: str,
    ) -> MemoryEntry:
        async with self._outside_run():
            entry = await self._entry(entry_id, expected_revision)
            if entry.content_sha256 != content_sha256:
                raise ToolError("memory_approval_stale", "memory_approval_stale")
            if self._evidence is None:
                raise ToolError("memory_evidence_unavailable", "memory_evidence_unavailable")
            evidence = await self._evidence.resolve(evidence_id)
            if evidence.sha256 != evidence_sha256 or entry.evidence_sha256 not in (
                None,
                evidence_sha256,
            ):
                raise ToolError("memory_evidence_changed", "memory_evidence_changed")
            if entry.status is MemoryStatus.COMMITTED:
                await self._fresh_source(entry)
                return entry
        if entry.status is MemoryStatus.PROPOSED:
            entry = await self.validate(
                entry_id,
                expected_revision=expected_revision,
                evidence_id=evidence_id,
                expected_evidence_sha256=evidence_sha256,
            )
        if entry.status is MemoryStatus.VALIDATED:
            entry = await self.approve(
                entry_id,
                expected_revision=expected_revision,
                content_sha256=content_sha256,
                approver=approver,
                approved_at=approved_at,
            )
        if entry.approval_sha256 is None:
            raise ToolError("memory_transition_invalid", "memory_transition_invalid")
        return await self.commit(
            entry_id, expected_revision=expected_revision, approval_sha256=entry.approval_sha256
        )

    async def approve(
        self,
        entry_id: str,
        *,
        expected_revision: int,
        content_sha256: str,
        approver: str,
        approved_at: str,
    ) -> MemoryEntry:
        async with self._outside_run():
            entry = await self._entry(entry_id, expected_revision)
            approved = entry.approve(
                expected_revision=expected_revision,
                content_sha256=content_sha256,
                approver=approver,
                approved_at=approved_at,
            )
            await self._fresh_source(entry)
            await self._check_note_sources(entry)
            await self._no_conflict(approved)
            return await self._store.replace(entry, approved)

    async def commit(
        self, entry_id: str, *, expected_revision: int, approval_sha256: str
    ) -> MemoryEntry:
        async with self._outside_run():
            entry = await self._entry(entry_id, expected_revision)
            committed = entry.commit(
                expected_revision=expected_revision, approval_sha256=approval_sha256
            )
            if committed == entry:
                return entry
            await self._fresh_source(entry)
            await self._check_note_sources(entry)
            await self._no_conflict(entry)
            note = parse_memory_note(entry.content)
            if note is not None and note.supersedes:
                history = await self._history_store()
                changes = [(entry, committed)]
                for source in note.supersedes:
                    old = await self._entry(source.entry_id, source.revision)
                    if (
                        old.status is not MemoryStatus.COMMITTED
                        or MemoryNoteSource.from_entry(old) != source
                    ):
                        raise ToolError("memory_reference_stale", "memory_reference_stale")
                    changes.append((old, old.supersede(expected_revision=source.revision)))
                await history.replace_many(tuple(changes))
                return committed
            return await self._store.replace(entry, committed)

    async def _no_conflict(self, entry: MemoryEntry) -> None:
        others = await self._store.snapshot(self._project_id)
        if any(
            other.entry_id != entry.entry_id
            and other.applicable_version == entry.applicable_version
            and other.topic == entry.topic
            and other.status
            in {MemoryStatus.VALIDATED, MemoryStatus.APPROVED, MemoryStatus.COMMITTED}
            and other.content_sha256 != entry.content_sha256
            and not permits_pending_supersession(entry, other)
            for other in others
        ):
            raise ToolError("memory_topic_conflict", "memory_topic_conflict")

    async def _fresh_source(self, entry: MemoryEntry) -> None:
        self._check_content(entry)
        if is_automatically_published(entry):
            if self.verify_automated_publication is None:
                raise ToolError(
                    "memory_publication_rule_revoked", "memory_publication_rule_revoked"
                )
            await self.verify_automated_publication(entry)
        if self._evidence is None or entry.evidence_sha256 is None:
            raise ToolError("memory_evidence_unavailable", "memory_evidence_unavailable")
        evidence = await self._evidence.resolve_sha256(entry.evidence_sha256)
        proposed = replace(
            entry,
            status=MemoryStatus.PROPOSED,
            validation_sha256=None,
            approved_by=None,
            approved_at=None,
            approved_revision=None,
            approval_sha256=None,
        )
        if validate_note_evidence(proposed, evidence).proposal_sha256 != entry.proposal_sha256:
            raise ToolError("memory_evidence_changed", "memory_evidence_changed")

    def _remember_policy(self, entry_id: str) -> None:
        """Bind this run's observed material to a proposal that actually persisted.

        Registration happens after a successful write, so a failing store cannot
        consume the quota, and the dict stays bounded by the store's own per-project
        entry cap. Nothing is evicted to make room: dropping a guard would silently
        weaken the raw-material protection of a record that still exists.
        """
        if self._run_policy is None:
            raise ToolError("memory_run_mismatch", "memory_run_mismatch")
        self._entry_policies[entry_id] = self._run_policy.copy()

    async def _remember_if_persisted(self, entry: MemoryEntry) -> None:
        """A durable write reported as failed still needs its guard.

        Publication can succeed and then fail to notify the caller. Treating that
        as "nothing was stored" left the record in place but unguarded, so the same
        run could wrap the same raw material again.
        """
        if entry.entry_id in self._entry_policies or self._run_policy is None:
            return
        try:
            stored = await self._store.get(self._project_id, entry.entry_id)
        except (MemoryStoreError, ToolError):
            return
        if stored is not None:
            self._remember_policy(entry.entry_id)

    async def propose(  # noqa: PLR0913 - explicit summary fields, scope is not caller input
        self,
        run_id: str,
        *,
        kind: MemoryKind,
        topic: str,
        content: str,
        paths: tuple[str, ...],
        error_type: str | None,
    ) -> MemoryEntry:
        if self._active_run != run_id:
            raise ToolError("memory_run_mismatch", "memory_run_mismatch")
        try:
            entry = MemoryEntry.propose(
                "memory_" + uuid.uuid4().hex,
                self._project_id,
                kind,
                topic=topic,
                content=content,
                source_run_id=run_id,
                applicable_version=self._version,
                paths=paths,
                error_type=error_type,
            )
            if parse_memory_note(content) is not None:
                raise ToolError("memory_note_tool_required", "memory_note_tool_required")
            self.check_content(entry)
            if self._run_policy is None:
                raise ToolError("memory_run_mismatch", "memory_run_mismatch")
            self._run_policy.check(content)
            stored = await self._store.create(entry)
            self._remember_policy(entry.entry_id)
            return stored
        except (MemoryValidationError, MemoryStoreError) as exc:
            if exc.code == "memory_committed_notification_failed":
                await self._remember_if_persisted(entry)
            raise ToolError(exc.code, exc.code) from None

    async def _history_store(self, *, require_enabled: bool = True) -> MemoryHistoryStore:
        if not isinstance(self._store, MemoryHistoryStore):
            raise ToolError("memory_history_unsupported", "memory_history_unsupported")
        if require_enabled and not await self._store.history_enabled():
            raise ToolError("memory_history_required", "memory_history_required")
        return self._store

    async def migrate_history(self) -> MemoryMigration:
        async with self._outside_run():
            return await (await self._history_store(require_enabled=False)).migrate_history()

    async def migrate_automation(self) -> MemoryMigration:
        async with self._outside_run():
            if not isinstance(self._store, MemoryAutomationStore):
                raise ToolError("memory_automation_unsupported", "memory_automation_unsupported")
            return await self._store.migrate_automation()

    async def review_history(
        self, entry_id: str, *, after_sequence: int = 0, limit: int = 20
    ) -> MemoryHistoryPage:
        async with self._outside_run():
            await self._entry(entry_id)
            history = await self._history_store()
            page = await history.history(
                self._project_id, entry_id, after_sequence=after_sequence, limit=limit
            )
            records = []
            for record in page.records:
                self.check_content(record.after)
                if record.before is not None:
                    self.check_content(record.before)
                publication = None
                if is_automatically_published(record.after) and isinstance(
                    self._store, MemoryAutomationStore
                ):
                    publication = await self._store.publication_for(record.after)
                records.append(
                    replace(record, publication=publication) if publication is not None else record
                )
            return replace(page, records=tuple(records))

    async def _check_note_sources(self, entry: MemoryEntry) -> None:
        note = parse_memory_note(entry.content)
        if note is None:
            return
        self.check_note_content(note)
        history = await self._history_store()
        for source in note.sources:
            if source in note.supersedes:
                old = await self._store.get(self._project_id, source.entry_id)
                if source.entry_id == entry.entry_id:
                    raise ToolError("memory_replacement_invalid", "memory_replacement_invalid")
            else:
                old = await history.revision(
                    self._project_id, source.entry_id, source.revision, source.proposal_sha256
                )
            if (
                old is None
                or old.status is not MemoryStatus.COMMITTED
                or old.applicable_version != self._version
                or MemoryNoteSource.from_entry(old) != source
            ):
                raise ToolError("memory_note_source_unavailable", "memory_note_source_unavailable")
            await self._fresh_source(old)

    async def merge_note(  # noqa: PLR0913 - trusted operator supplies explicit draft identity and scope
        self,
        *,
        entry_id: str,
        kind: MemoryKind,
        topic: str,
        source_run_id: str,
        note: MemoryNote,
        paths: tuple[str, ...] = (),
        error_type: str | None = None,
    ) -> MemoryEntry:
        async with self._outside_run():
            await self._history_store()
            entry = MemoryEntry.propose(
                entry_id,
                self._project_id,
                kind,
                topic=topic,
                content=note.to_content(),
                source_run_id=source_run_id,
                applicable_version=self._version,
                paths=paths,
                error_type=error_type,
            )
            self.check_content(entry)
            await self._check_note_sources(entry)
            return await self._store.create(entry)

    async def revise_note(
        self, entry_id: str, *, expected_revision: int, source_run_id: str, note: MemoryNote
    ) -> MemoryEntry:
        async with self._outside_run():
            await self._history_store()
            old = await self._entry(entry_id, expected_revision)
            revised = old.revise(
                content=note.to_content(),
                expected_revision=expected_revision,
                source_run_id=source_run_id,
            )
            self.check_content(revised)
            await self._check_note_sources(revised)
            return await self._store.replace(old, revised)

    async def propose_note(  # noqa: PLR0913 - scope and actor identity are trusted, content is typed data
        self,
        run_id: str,
        *,
        kind: MemoryKind,
        topic: str,
        note: MemoryNote,
        paths: tuple[str, ...] = (),
        error_type: str | None = None,
    ) -> MemoryEntry:
        if self._active_run != run_id or self._run_policy is None:
            raise ToolError("memory_run_mismatch", "memory_run_mismatch")
        try:
            await self._history_store()
            entry = MemoryEntry.propose(
                "memory_" + uuid.uuid4().hex,
                self._project_id,
                kind,
                topic=topic,
                content=note.to_content(),
                source_run_id=run_id,
                applicable_version=self._version,
                paths=paths,
                error_type=error_type,
            )
            self.check_content(entry)
            for value in (
                note.to_content(),
                note.trigger,
                note.rule,
                note.verification,
                *note.exceptions,
                entry.topic,
                *entry.paths,
                entry.error_type or "",
            ):
                self._run_policy.check(value)
            await self._check_note_sources(entry)
            stored = await self._store.create(entry)
            self._remember_policy(entry.entry_id)
            return stored
        except (MemoryValidationError, MemoryStoreError, MemoryEvidenceError) as exc:
            if exc.code == "memory_committed_notification_failed":
                await self._remember_if_persisted(entry)
            raise ToolError(exc.code, exc.code) from None


class _QueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)
    paths: list[Annotated[str, Field(min_length=1, max_length=MAX_MEMORY_PATH_CHARS)]] = Field(
        default_factory=list, max_length=MAX_MEMORY_PATHS
    )
    error_type: str | None = Field(default=None, min_length=1, max_length=MAX_MEMORY_ERROR_CHARS)


class _ProposalInput(_QueryInput):
    kind: Literal["environment", "repair", "diagnosis"]
    topic: str = Field(pattern=r"^[a-z][a-z0-9_]{0,127}$")
    content: str = Field(min_length=1, max_length=MAX_MEMORY_BYTES)


class RetrieveMemoryTool:
    input_model = _QueryInput
    definition = ToolDefinition(
        "retrieve_memory",
        "Prepare a bounded project memory view for Context; return provenance acknowledgements.",
        schema_for(_QueryInput),
        permissions=("memory.read", "memory.evidence.read"),
    )

    def __init__(self, service: MemoryService) -> None:
        self._service = service

    async def execute(self, arguments: BaseModel) -> JsonValue:
        del arguments
        raise ToolError("memory_run_required", "memory_run_required")

    async def execute_in_run(self, arguments: BaseModel, *, run_id: str, step_id: int) -> JsonValue:
        del step_id
        parsed = _QueryInput.model_validate(arguments)
        selected = await self._service.retrieve(
            run_id, paths=tuple(parsed.paths), error_type=parsed.error_type
        )
        return {
            "entries": [
                {
                    "entry_id": entry.entry_id,
                    "revision": entry.revision,
                    "content_sha256": entry.content_sha256,
                    "evidence_sha256": entry.evidence_sha256,
                }
                for entry in selected.entries
            ],
            "omissions": [
                {"entry_id": item.entry_id, "reason": item.reason} for item in selected.omissions
            ],
        }


class ProposeMemoryTool:
    input_model = _ProposalInput
    definition = ToolDefinition(
        "propose_memory",
        "Propose a short project summary. It remains unverified and unavailable as memory.",
        schema_for(_ProposalInput),
        side_effects=True,
        permissions=("memory.propose",),
        approval_required=False,
    )

    def __init__(self, service: MemoryService) -> None:
        self._service = service

    async def execute(self, arguments: BaseModel) -> JsonValue:
        del arguments
        raise ToolError("memory_run_required", "memory_run_required")

    async def execute_in_run(self, arguments: BaseModel, *, run_id: str, step_id: int) -> JsonValue:
        del step_id
        parsed = _ProposalInput.model_validate(arguments)
        entry = await self._service.propose(
            run_id,
            kind=MemoryKind(parsed.kind),
            topic=parsed.topic,
            content=parsed.content,
            paths=tuple(parsed.paths),
            error_type=parsed.error_type,
        )
        return {
            "entry_id": entry.entry_id,
            "status": entry.status.value,
            "revision": entry.revision,
            "content_sha256": entry.content_sha256,
            "source_run_id": entry.source_run_id,
        }
