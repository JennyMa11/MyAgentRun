"""Factual workspace changes and outstanding checks, independent of planning policy."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import PurePath

from myagentrun.domain.models import ToolCall, ToolObservation, ToolStatus

EDIT_TOOLS = frozenset({"patch_file", "write_file"})
CHECK_TOOLS = frozenset({"test", "build", "shell"})
_PYTHON_ERROR = re.compile(r"\b([A-Za-z]{1,64}Error):")


def evidence_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def _edit_path(call: ToolCall) -> str:
    path = call.arguments.get("path")
    return str(PurePath(path)) if isinstance(path, str) and path else ""


def operation_scope(call: ToolCall) -> str:
    """Match edits by lexical path. Never resolve a path or retain raw command text here."""
    if call.name in EDIT_TOOLS:
        return "edit:" + _edit_path(call)
    if call.name in CHECK_TOOLS:
        return call.name + evidence_digest(
            (call.arguments.get("argv"), call.arguments.get("cwd", "."))
        )
    return call.name + evidence_digest(call.arguments)


def failure_code(observation: ToolObservation) -> str:
    if observation.status is not ToolStatus.SUCCEEDED:
        return observation.error.code if observation.error else observation.status.value
    result = observation.result
    if isinstance(result, dict):
        exit_code = result.get("exit_code")
        if type(exit_code) is int and exit_code != 0:
            stderr = result.get("stderr")
            error = _PYTHON_ERROR.search(stderr) if isinstance(stderr, str) else None
            return error.group(1) if error else f"exit_code={exit_code}"
    return ""


@dataclass(slots=True)
class WorkspaceProgress:
    """Track only observed outcomes. A failed edit and an earlier write can coexist."""

    modified: dict[str, int] = field(default_factory=dict)
    unresolved_edits: dict[str, str] = field(default_factory=dict)
    open_checks: dict[str, str] = field(default_factory=dict)
    _failures: dict[str, int] = field(default_factory=dict)

    @property
    def sources(self) -> set[int]:
        return set(self.modified.values()) | set(self._failures.values())

    def observe(self, call: ToolCall, observation: ToolObservation, index: int) -> str:
        code = failure_code(observation)
        if call.name in EDIT_TOOLS:
            path = _edit_path(call)
            if code:
                self.unresolved_edits[path] = code
                self._failures["edit:" + path] = index
            elif path:
                self.modified[path] = index
                # A schema error with no target can only be resolved by a valid edit.
                for target in (path, ""):
                    self.unresolved_edits.pop(target, None)
                    self._failures.pop("edit:" + target, None)
        elif call.name in CHECK_TOOLS:
            scope = operation_scope(call)
            if code:
                self.open_checks[scope] = f"{call.name}: {code}"
                self._failures[scope] = index
            elif isinstance(observation.result, dict) and observation.result.get("exit_code") == 0:
                self.open_checks.pop(scope, None)
                self._failures.pop(scope, None)
        return code
