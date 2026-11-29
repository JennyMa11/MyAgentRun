"""Bracket the entire injected runner, including all start/end hooks and cleanup."""

import uuid

from myagentrun.domain import Message, RunResult
from myagentrun.ports import AgentRunner
from myagentrun.runtime.memory import MemoryService
from myagentrun.runtime.memory_automation import MemoryAutomation


class MemoryAgentRunner:
    def __init__(
        self, inner: AgentRunner, memory: MemoryService, automation: MemoryAutomation | None = None
    ) -> None:
        self._inner = inner
        self._memory = memory
        self._automation = automation

    async def run(
        self, task: str, *, run_id: str | None = None, prior_history: tuple[Message, ...] = ()
    ) -> RunResult:
        actual_id = run_id if run_id is not None else uuid.uuid4().hex
        automation = self._automation
        if automation is None:
            return await self._run(task, actual_id, prior_history)
        async with automation.run_lock:
            return await self._run(task, actual_id, prior_history)

    async def _run(
        self, task: str, actual_id: str, prior_history: tuple[Message, ...]
    ) -> RunResult:
        automation = self._automation
        capture = await automation.before(actual_id) if automation is not None else None
        self._memory.begin_run(actual_id, task=task)
        unsubscribe = (
            automation.events.subscribe("*", capture.observe)
            if automation is not None and capture is not None
            else None
        )
        try:
            return await self._inner.run(task, run_id=actual_id, prior_history=prior_history)
        finally:
            if unsubscribe is not None:
                unsubscribe()
            self._memory.end_run(actual_id)
            if automation is not None and capture is not None:
                automation.after(actual_id, capture)
