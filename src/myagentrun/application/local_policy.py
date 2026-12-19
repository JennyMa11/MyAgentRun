"""Compact, run-owned progress and recovery policies for local-first execution."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

from myagentrun.domain import REDACTED, ToolCall, ToolObservation, ToolStatus
from myagentrun.domain.diagnostics import diagnostics
from myagentrun.domain.workspace import (
    CHECK_TOOLS,
    EDIT_TOOLS,
    WorkspaceProgress,
    evidence_digest,
    failure_code,
    operation_scope,
)

_RECOVERY_THRESHOLD = 3
_STOP_THRESHOLD = 6
_READS = frozenset({"read_file", "search", "list_files", "search_code", "find_symbol"})
_RECOVERY_HINTS = {
    "patch_mismatch": "Read the current file range before making a new patch.",
    "patch_ambiguous": "Inspect occurrences and specify the intended one.",
    "command_failed": "Check the executable and the configured command allowlist.",
    "tool_timeout": "Narrow the operation before retrying.",
    "invalid_arguments": "Use the tool's declared input schema.",
    "permission_denied": "Respect the denied permission and explain the blocker.",
    "approval_denied": "Respect the denied permission and explain the blocker.",
    "sandbox_violation": "Stay inside the authorized workspace and report the restriction.",
}


def _hint(code: str, *, check: bool) -> str:
    if code in _RECOVERY_HINTS:
        return _RECOVERY_HINTS[code]
    if code in {"IndentationError", "SyntaxError"}:
        return "Read the exact failing lines and fix Python syntax before testing again."
    if check:
        return "Inspect the failing test diagnostics and relevant code."
    return "Inspect the error before changing strategy."


@dataclass(slots=True)
class LocalPlanState:
    goal: str
    recovery_enabled: bool = True
    current_step: str = "inspect"
    completed_steps: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    recovery_hint: str = ""
    _progress: WorkspaceProgress = field(default_factory=WorkspaceProgress)

    @property
    def modified_files(self) -> list[str]:
        return list(self._progress.modified)

    @property
    def unresolved_edits(self) -> dict[str, str]:
        return self._progress.unresolved_edits

    @property
    def unresolved_edit(self) -> bool:
        return bool(self.unresolved_edits)

    def observe(self, call: ToolCall, observation: ToolObservation) -> None:
        """Advance the plan without inferring that unrelated work fixed a failure."""
        code = self._progress.observe(call, observation, -1)
        if code:
            blocker = f"{call.name}: {code}"
            self.blockers = list(dict.fromkeys((*self._progress.open_checks.values(), blocker)))
            self.current_step = "recover"
            self.recovery_hint = (
                _hint(code, check=call.name in CHECK_TOOLS) if self.recovery_enabled else ""
            )
            return

        if call.name in EDIT_TOOLS:
            self._advance("edit", "test")
        elif call.name in CHECK_TOOLS:
            self._advance("test", "finish")
        else:
            self._advance("inspect", "edit")
        self.blockers = list(dict.fromkeys(self._progress.open_checks.values()))
        self.recovery_hint = ""
        if self.unresolved_edits:
            self.current_step = "recover"
            if self.recovery_enabled:
                self.recovery_hint = _hint(next(iter(self.unresolved_edits.values())), check=False)
        elif self.blockers and self.current_step == "finish":
            self.current_step = "recover"

    def _advance(self, completed: str, next_step: str) -> None:
        if completed not in self.completed_steps:
            self.completed_steps.append(completed)
        self.current_step = next_step

    def render(self) -> str:
        return json.dumps(
            {
                "goal": self.goal,
                "current_step": self.current_step,
                "completed_steps": self.completed_steps,
                "blockers": self.blockers,
                "modified_files": self.modified_files,
                "recovery_hint": self.recovery_hint,
                "unresolved_edit": self.unresolved_edit,
                "unresolved_edits": self.unresolved_edits,
            },
            ensure_ascii=False,
            sort_keys=True,
        )


@dataclass(slots=True)
class RepetitionGuard:
    """Recover after three observations of a pattern, stop after six."""

    include_errors: bool = True
    signature: str = ""
    count: int = 0
    error_signature: str = ""
    error_count: int = 0
    pattern: str = ""
    occurrences: int = 0
    _error_scope: str = ""
    _error_evidence: str = ""
    _previous_read: str = ""
    _read_streak: int = 0

    def observe(
        self, call: ToolCall, observation: ToolObservation
    ) -> Literal["continue", "recover", "stop"]:
        if (
            call.name in _READS
            and observation.status is ToolStatus.SUCCEEDED
            and (
                observation.truncated
                or (isinstance(observation.result, dict) and observation.result.get("truncated"))
                or REDACTED in str(observation.result)
                or REDACTED in str(call.arguments)
            )
        ):
            self.count = self._read_streak = self.occurrences = 0
            self.signature = self._previous_read = self.pattern = ""
            if self.include_errors:
                self._observe_error(call, observation)
            return "continue"
        signature = evidence_digest(
            (
                call.name,
                call.arguments,
                observation.status,
                observation.result,
                observation.error.code if observation.error else None,
            )
        )
        self.count = self.count + 1 if signature == self.signature else 1
        pairs = self._read_pairs(call, observation, signature)
        self.signature = signature
        errors = self._observe_error(call, observation) if self.include_errors else 0
        self.pattern, self.occurrences = max(
            (("error", errors), ("action", self.count), ("read_pair", pairs)),
            key=lambda item: item[1],
        )
        if self.occurrences >= _STOP_THRESHOLD:
            return "stop"
        if self.occurrences == _RECOVERY_THRESHOLD:
            return "recover"
        return "continue"

    def _read_pairs(self, call: ToolCall, observation: ToolObservation, signature: str) -> int:
        """Count complete AB cycles only. Any change or write breaks the streak."""
        if call.name not in _READS or observation.status is not ToolStatus.SUCCEEDED:
            self._read_streak = 0
        elif not self._read_streak or signature == self.signature:
            self._read_streak = 1
        elif signature != self._previous_read:
            self._read_streak = 2
        else:
            self._read_streak += 1
        self._previous_read = self.signature
        return self._read_streak // 2 if self._read_streak % 2 == 0 else 0

    def _observe_error(self, call: ToolCall, observation: ToolObservation) -> int:
        scope = operation_scope(call)
        code = failure_code(observation)
        if not code:
            if scope == self._error_scope:
                self.error_count = 0
                self.error_signature = self._error_scope = self._error_evidence = ""
            return 0
        detail: object = diagnostics(observation.result, limit=2)
        if not detail and isinstance(observation.result, dict):
            detail = observation.result.get("diagnostics") or []
        evidence = evidence_digest((call.name, scope, code, detail))
        self.error_count = self.error_count + 1 if evidence == self._error_evidence else 1
        self._error_evidence = evidence
        self._error_scope = scope
        self.error_signature = f"{call.name}:{code}"
        return self.error_count
