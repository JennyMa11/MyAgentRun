"""One bounded, resumable consolidation opportunity before each coding run."""

from __future__ import annotations

import hashlib
import os
import uuid
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict
from typing import cast

from myagentrun.domain import AgentBudget, JsonValue, ToolCall, ToolStatus
from myagentrun.domain.memory import MemoryStatus
from myagentrun.domain.memory_automation import (
    MemoryCandidate,
    MemoryConsolidationJob,
    consolidation_batch_ready,
)
from myagentrun.domain.memory_consolidation import (
    DEFAULT_CONSOLIDATION_BUDGET,
    MAX_CONSOLIDATION_ITEMS,
    ConsolidationFact,
    ConsolidationInput,
)
from myagentrun.domain.memory_notes import MemoryNoteSource
from myagentrun.memory_consolidation import ConsolidateMemoryTool
from myagentrun.ports import EventStream, Model
from myagentrun.ports.memory import ConsolidationDispatcher, MemoryEvidenceError, MemoryStoreError
from myagentrun.runtime.memory import MemoryService
from myagentrun.runtime.memory_automation import MemoryAutomation
from myagentrun.tools.runtime import PermissionAuthorizer, ToolError, ToolRegistry, ToolRuntime

type ConsolidationEvents = Callable[[str], EventStream]


class MemoryConsolidationScheduler:
    def __init__(
        self,
        automation: MemoryAutomation,
        memory: MemoryService,
        execute: ConsolidationDispatcher,
    ) -> None:
        self._automation = automation
        self._memory = memory
        self._execute = execute
        self._active: set[str] = set()

    async def process(self) -> dict[str, JsonValue]:
        automation = self._automation
        policy = await automation.current_policy()
        if not policy.enabled:
            return {"status": "paused"}
        reconciled = await self._reconcile()
        candidates = _select_batch(
            await automation.store.pending_candidates(automation.project_id, automation.version)
        )
        if not candidates:
            return {"status": "waiting", "reconciled": reconciled}
        sources = await self._sources(frozenset(candidate.topic for candidate in candidates))
        inputs = ConsolidationInput(policy.operator_id, sources, tuple(map(_fact, candidates)))
        job = MemoryConsolidationJob(
            inputs.input_sha256, "consolidation_" + uuid.uuid4().hex, os.getpid()
        )
        current = await automation.current_policy()
        if not current.enabled or policy.operator_id != current.operator_id:
            return {"status": "paused", "reconciled": reconciled}
        self._active.add(job.run_id)
        try:
            reserved = await automation.store.reserve_consolidation(
                automation.project_id, automation.version, job, candidates
            )
            if not reserved:
                return {"status": "already_seen", "reconciled": reconciled}
            try:
                outcome = await self._execute.run(job, inputs, DEFAULT_CONSOLIDATION_BUDGET)
            except Exception:
                await automation.store.finish_consolidation(
                    automation.project_id, automation.version, job, "failed"
                )
                raise
            await automation.store.finish_consolidation(
                automation.project_id, automation.version, job, outcome
            )
            return {
                "status": outcome,
                "reconciled": reconciled,
                "run_id": job.run_id,
                "input_sha256": job.input_sha256,
            }
        finally:
            self._active.remove(job.run_id)

    async def _reconcile(self) -> int:
        automation = self._automation
        jobs = await automation.store.unfinished_consolidations(
            automation.project_id, automation.version
        )
        count = 0
        for job in jobs:
            if job.run_id in self._active or _other_process_is_alive(job.owner_pid):
                continue
            drafts = await self._memory.review_consolidation(job.run_id)
            await automation.store.finish_consolidation(
                automation.project_id,
                automation.version,
                job,
                "reconciled" if drafts else "interrupted",
            )
            count += 1
        return count

    async def _sources(self, topics: frozenset[str]) -> tuple[MemoryNoteSource, ...]:
        automation = self._automation
        sources = []
        for entry in await automation.store.snapshot(automation.project_id):
            if (
                entry.applicable_version != automation.version
                or entry.status is not MemoryStatus.COMMITTED
                or entry.topic not in topics
            ):
                continue
            try:
                await self._memory.check_source(entry)
            except (MemoryEvidenceError, MemoryStoreError, ToolError):
                continue
            sources.append(MemoryNoteSource.from_entry(entry))
            if len(sources) == MAX_CONSOLIDATION_ITEMS:
                break
        return tuple(sources)


class ConsolidationExecutor:
    def __init__(
        self,
        model: Model,
        memory: MemoryService,
        permissions: PermissionAuthorizer,
        events_for: ConsolidationEvents,
        denied: frozenset[str],
    ) -> None:
        self._model = model
        self._memory = memory
        self._permissions = permissions
        self._events_for = events_for
        self._denied = denied

    async def run(
        self, job: MemoryConsolidationJob, inputs: ConsolidationInput, budget: AgentBudget
    ) -> str:
        events = self._events_for(job.run_id)
        tool = ConsolidateMemoryTool(
            self._memory,
            model_factory=lambda: self._model,
            events=events,
            operator_id=inputs.operator_id,
            denied_tools=self._denied,
            reserved_run_id=job.run_id,
        )
        if inputs.input_sha256 != job.input_sha256:
            raise ToolError(
                "memory_consolidation_input_changed", "memory_consolidation_input_changed"
            )
        registry = ToolRegistry()
        registry.register(tool)
        runtime = ToolRuntime(registry, self._permissions, events)
        arguments: dict[str, JsonValue] = {
            "materials_authorized": True,
            "redacted": True,
            "sources": cast("JsonValue", [asdict(source) for source in inputs.sources]),
            "facts": cast("JsonValue", [asdict(fact) for fact in inputs.facts]),
            **cast("dict[str, JsonValue]", asdict(budget)),
        }
        result = await runtime.execute(
            ToolCall("dispatch_" + job.run_id, tool.definition.name, arguments),
            "dispatch_" + job.run_id,
            1,
        )
        if result.status is ToolStatus.TIMED_OUT:
            return "budget_exhausted"
        if result.status is not ToolStatus.SUCCEEDED or not isinstance(result.result, dict):
            return "failed"
        status = result.result.get("status")
        if isinstance(status, str) and status in {
            "finished",
            "failed",
            "cancelled",
            "budget_exhausted",
        }:
            return status
        return "failed"


def _select_batch(candidates: tuple[MemoryCandidate, ...]) -> tuple[MemoryCandidate, ...]:
    if len(candidates) >= MAX_CONSOLIDATION_ITEMS:
        return candidates[:MAX_CONSOLIDATION_ITEMS]
    by_topic: dict[str, list[MemoryCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_topic[candidate.topic].append(candidate)
    for group in by_topic.values():
        if consolidation_batch_ready(tuple(group)):
            return tuple(group)
    return ()


def _fact(candidate: MemoryCandidate) -> ConsolidationFact:
    content = f"Executed {candidate.tool} reported {candidate.outcome}."
    return ConsolidationFact(
        "fact_" + candidate.candidate_id,
        candidate.source_run_id,
        content,
        hashlib.sha256(content.encode()).hexdigest(),
    )


def _other_process_is_alive(pid: int) -> bool:
    if pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
