"""Regenerate compact workspace facts when the model loses original tool replies."""

import json
from collections.abc import Collection
from dataclasses import replace
from typing import cast

from myagentrun.domain import (
    ErrorInfo,
    JsonValue,
    Message,
    Role,
    ToolCall,
    ToolObservation,
    ToolStatus,
)
from myagentrun.domain.workspace import CHECK_TOOLS, EDIT_TOOLS, WorkspaceProgress

_RELEVANT = CHECK_TOOLS | EDIT_TOOLS


def _replay(progress: WorkspaceProgress, call: ToolCall, message: Message, index: int) -> None:
    try:
        data = json.loads(message.content)
        if not isinstance(data, dict):
            return
        status = ToolStatus(data.get("status", ""))
    except (ValueError, RecursionError):
        return
    result = data.get("result")
    error = data.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    observation = ToolObservation(
        call.call_id,
        call.name,
        status,
        result,
        error=ErrorInfo(code, "") if isinstance(code, str) else None,
    )
    if call.name in EDIT_TOOLS and status is ToolStatus.SUCCEEDED:
        # A pre-tool hook can rewrite the target. Trust only the observed write path.
        if not isinstance(result, dict) or not isinstance(result.get("path"), str):
            return
        call = replace(call, arguments={"path": result["path"]})
    progress.observe(call, observation, index)


def _covered_by_plan(message: Message | None, progress: WorkspaceProgress) -> bool:
    """A new task starts a fresh plan, which may not cover earlier observed edits."""
    if message is None:
        return False
    try:
        state = json.loads(message.content)
    except (ValueError, RecursionError):
        return False
    return (
        isinstance(state, dict)
        and state.get("modified_files") == list(progress.modified)
        and state.get("unresolved_edits") == progress.unresolved_edits
        and state.get("blockers") == list(dict.fromkeys(progress.open_checks.values()))
    )


def workspace_progress(
    history: tuple[Message, ...], omitted: Collection[int], metadata: dict[str, JsonValue]
) -> Message | None:
    """Include sourced, unresolved facts only if a relevant result actually fell out."""
    if not any(history[i].role is Role.TOOL and history[i].name in _RELEVANT for i in omitted):
        return None
    progress = WorkspaceProgress()
    plan: Message | None = None
    calls: dict[str, ToolCall] = {}
    for i, message in enumerate(history):
        if message.role is Role.ASSISTANT:
            calls = {call.call_id: call for call in message.tool_calls if call.name in _RELEVANT}
        elif message.role is Role.TOOL and message.tool_call_id in calls:
            call = calls.pop(message.tool_call_id)
            if call.name == message.name:
                _replay(progress, call, message, i)
        else:
            if message.role is not Role.TOOL:
                calls.clear()
            if message.role is Role.SYSTEM and message.name == "plan_state":
                plan = message
    indices = progress.sources
    if indices.isdisjoint(omitted) or _covered_by_plan(plan, progress):
        return None
    metadata["workspace_progress_source_indices"] = cast("list[JsonValue]", sorted(indices))
    return Message(
        Role.USER,
        json.dumps(
            {
                "modified_files": list(progress.modified),
                "unresolved_edits": progress.unresolved_edits,
                "failed_checks": list(progress.open_checks.values()),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        name="workspace_progress",
    )
