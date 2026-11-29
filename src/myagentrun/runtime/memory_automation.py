"""Trusted runtime capture of bounded structured memory candidates."""

import asyncio
import hashlib
import uuid
from collections.abc import Awaitable, Callable
from typing import cast

from pydantic import BaseModel, ConfigDict

from myagentrun.domain import Event, JsonValue, ToolCall, ToolDefinition, ToolStatus
from myagentrun.domain.memory_automation import (
    MAX_MEMORY_CANDIDATES,
    CandidateOutcome,
    CandidateTool,
    MemoryAutomationPolicy,
    MemoryCandidate,
)
from myagentrun.ports import EventStream
from myagentrun.ports.memory import (
    MemoryAutomationPolicySource,
    MemoryAutomationStore,
    MemoryEvidenceError,
    MemoryStoreError,
)
from myagentrun.runtime.memory_publication import MemoryPublisher
from myagentrun.tools.runtime import PermissionAuthorizer, ToolError, ToolRegistry, ToolRuntime

_CAPTURE_TOOLS = frozenset({"test", "read_file", "write_file", "patch_file"})
_TERMINAL = frozenset({"finished", "failed", "cancelled", "budget_exhausted"})
_RUN_FAILURES = frozenset(
    {
        "file_not_found",
        "file_backend_failed",
        "command_failed",
        "patch_mismatch",
        "patch_ambiguous",
        "file_exists",
        "internal_tool_error",
        "invalid_range",
    }
)


class MemoryCandidateCapture:
    """Accept only matching start/completion pairs on the trusted event stream."""

    def __init__(self, run_id: str) -> None:
        self._run_id = run_id
        self._pending: set[tuple[int, str, str]] = set()
        self._facts: dict[str, MemoryCandidate] = {}
        self.closed = False
        self.truncated = False

    @property
    def facts(self) -> tuple[MemoryCandidate, ...]:
        return tuple(self._facts.values())

    async def observe(self, event: Event) -> None:
        if event.run_id != self._run_id or self.closed or event.schema_version != "1.0":
            return
        if event.name == "run_finished":
            terminal = event.data.get("status")
            self.closed = isinstance(terminal, str) and terminal in _TERMINAL
            self._pending.clear()
            return
        if event.name not in {"tool_call_started", "tool_call_completed"}:
            return
        self._observe_tool(event)

    def _observe_tool(self, event: Event) -> None:
        tool = event.data.get("tool")
        call = event.data.get("call_id")
        if not isinstance(tool, str) or tool not in _CAPTURE_TOOLS or not isinstance(call, str):
            return
        call_sha256 = hashlib.sha256(call.encode(errors="surrogatepass")).hexdigest()
        key = (event.step_id, tool, call_sha256)
        if event.name == "tool_call_started":
            if len(self._pending) < MAX_MEMORY_CANDIDATES:
                self._pending.add(key)
            else:
                self.truncated = True
            return
        if key not in self._pending:
            return
        self._pending.remove(key)
        outcome = self._outcome(event, cast("CandidateTool", tool))
        if outcome is None:
            return
        candidate = MemoryCandidate(self._run_id, call_sha256, cast("CandidateTool", tool), outcome)
        if len(self._facts) >= MAX_MEMORY_CANDIDATES:
            self.truncated = True
            return
        self._facts.setdefault(candidate.candidate_id, candidate)

    @staticmethod
    def _outcome(event: Event, tool: CandidateTool) -> CandidateOutcome | None:
        status = event.data.get("status")
        if status == "failed":
            error = event.data.get("error")
            code = error.get("code") if isinstance(error, dict) else None
            return "tool_failed" if isinstance(code, str) and code in _RUN_FAILURES else None
        if status == "timed_out":
            return "tool_timeout"
        if status == "succeeded" and tool == "test":
            result = event.data.get("result")
            if (
                isinstance(result, dict)
                and type(result.get("exit_code")) is int
                and result.get("timed_out") is False
            ):
                return "check_passed" if result["exit_code"] == 0 else "check_failed"
        return None


class _Empty(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Maintenance:
    input_model = _Empty

    def __init__(
        self, name: str, action: Callable[[], Awaitable[dict[str, JsonValue]]], *, write: bool
    ) -> None:
        self.definition = ToolDefinition(
            name,
            "Run the explicitly configured project memory automation phase.",
            {"type": "object", "additionalProperties": False},
            permissions=("memory.automation",),
            side_effects=write,
            approval_required=False,
            timeout_seconds=60,
        )
        self._action = action

    async def execute(self, arguments: BaseModel) -> JsonValue:
        del arguments
        try:
            return await self._action()
        except (MemoryEvidenceError, MemoryStoreError) as exc:
            raise ToolError(exc.code, exc.code) from None


class MemoryAutomation:
    def __init__(  # noqa: PLR0913 - explicit scoped runtime dependencies
        self,
        store: MemoryAutomationStore,
        policy: MemoryAutomationPolicySource,
        events: EventStream,
        permissions: PermissionAuthorizer,
        *,
        project_id: str,
        version: str,
    ) -> None:
        self.store = store
        self.policy = policy
        self.events = events
        self.permissions = permissions
        self.project_id = project_id
        self.version = version
        self.run_lock = asyncio.Lock()
        self._candidate_write: asyncio.Task[None] | None = None
        self.publisher: MemoryPublisher | None = None
        self.consolidate: Callable[[], Awaitable[dict[str, JsonValue]]] | None = None

    async def current_policy(self) -> MemoryAutomationPolicy:
        policy = await self.policy.read()
        if (policy.project_id, policy.applicable_version) != (self.project_id, self.version):
            raise MemoryEvidenceError("memory_automation_scope_mismatch")
        return policy

    async def before(self, source_run_id: str) -> MemoryCandidateCapture | None:
        await self.drain_candidates()

        async def prepare() -> dict[str, JsonValue]:
            policy = await self.current_policy()
            if not policy.enabled:
                return {"enabled": False}
            if not await self.store.automation_enabled():
                raise MemoryStoreError("memory_automation_migration_required")
            return {"enabled": True}

        receipt = await self._invoke(
            "prepare_memory_automation", source_run_id, prepare, write=False
        )
        if receipt.get("enabled") is True:
            if self.publisher is not None:
                await self._invoke(
                    "publish_memory_facts", source_run_id, self.publisher.publish, write=True
                )
            if self.consolidate is not None:
                await self._invoke(
                    "process_memory_consolidation", source_run_id, self.consolidate, write=True
                )
            return MemoryCandidateCapture(source_run_id)
        return None

    def after(self, source_run_id: str, capture: MemoryCandidateCapture) -> None:
        if capture.closed and capture.facts:
            self._candidate_write = asyncio.create_task(self._seal(source_run_id, capture))

    async def drain_candidates(self) -> None:
        pending = self._candidate_write
        if pending is not None:
            await asyncio.shield(pending)
            self._candidate_write = None

    async def _seal(self, source_run_id: str, capture: MemoryCandidateCapture) -> None:

        async def seal() -> dict[str, JsonValue]:
            policy = await self.current_policy()
            if not policy.enabled:
                return {"enabled": False}
            count = await self.store.seal_candidates(self.project_id, self.version, capture.facts)
            return {"sealed": count, "truncated": capture.truncated}

        await self._invoke("seal_memory_candidates", source_run_id, seal, write=True)

    async def _invoke(
        self,
        name: str,
        source_run_id: str,
        action: Callable[[], Awaitable[dict[str, JsonValue]]],
        *,
        write: bool,
    ) -> dict[str, JsonValue]:
        operation_id = f"memory_automation_{uuid.uuid4().hex}"
        registry = ToolRegistry()
        registry.register(_Maintenance(name, action, write=write))
        tools = ToolRuntime(registry, self.permissions, self.events)
        result = await tools.execute(ToolCall(operation_id, name, {}), operation_id, 1)
        payload = result.result if isinstance(result.result, dict) else {}
        await self.events.publish(
            Event(
                "memory_automation_phase_completed",
                operation_id,
                1,
                {
                    "source_run_sha256": hashlib.sha256(
                        source_run_id.encode(errors="surrogatepass")
                    ).hexdigest(),
                    "phase": name,
                    "status": result.status.value,
                    "reason": result.error.code if result.error else None,
                    "result": payload,
                },
            )
        )
        return payload if result.status is ToolStatus.SUCCEEDED else {}
