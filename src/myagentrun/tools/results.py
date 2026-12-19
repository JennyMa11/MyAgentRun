"""Tool result normalization, truncation, and artifact storage."""

from __future__ import annotations

import json
import time
from pathlib import Path

from myagentrun.domain import JsonValue, ToolCall, ToolObservation, ToolStatus, redact_value
from myagentrun.domain.diagnostics import diagnostics
from myagentrun.domain.session import sanitize_call
from myagentrun.infrastructure.artifacts import write_artifact


def summarize(name: str, result: JsonValue) -> str:
    if isinstance(result, dict):
        exit_code = result.get("exit_code")
        if isinstance(exit_code, int):
            return f"{name} exited {exit_code}"
        matches = result.get("matches") or result.get("candidates") or result.get("symbols")
        if isinstance(matches, list):
            return f"{name} returned {len(matches)} items"
        path = result.get("path")
        if isinstance(path, str):
            return f"{name}: {path}"
    return f"{name} completed"


class LocalArtifactStore:
    """Persist oversized observations outside normal model context."""

    def __init__(self, workspace: Path) -> None:
        self._root = workspace.resolve(strict=True)

    def write(self, run_id: str, content: str) -> str:
        """Write one UTF-8 artifact and return a workspace-relative path."""
        return write_artifact(self._root, run_id, content)


def _size(value: JsonValue) -> int:
    return len(json.dumps(value, ensure_ascii=False))


def _fit_text(text: str, room: int) -> str:
    """Fit the escaped JSON string content, measured without the enclosing quotes."""
    low, high = 0, min(len(text), max(0, room))
    if _size(text[:high]) <= room + 2:
        return text[:high]
    while low < high:
        middle = (low + high + 1) // 2
        if _size(text[:middle]) <= room + 2:
            low = middle
        else:
            high = middle - 1
    return text[:low]


def _keep_diagnostics(result: JsonValue, kept: dict[str, JsonValue], limit: int) -> None:
    lines: list[JsonValue] = []
    for line in diagnostics(result):
        room = limit - _size({**kept, "diagnostics": [*lines, ""]})
        if room <= 0:
            break
        excerpt = _fit_text(line, room)
        if excerpt:
            lines.append(excerpt)
        if excerpt != line:
            break
    if lines:
        kept["diagnostics"] = lines


def _bounded(
    result: JsonValue, serialized: str, summary: str, limit: int, *, normalize: bool
) -> JsonValue:
    """Admit only whole fields. A process outcome is never inferred from a preview."""
    kept: dict[str, JsonValue] = {}
    if (
        isinstance(result, dict)
        and type(result.get("exit_code")) is int
        and type(result.get("timed_out")) is bool
    ):
        kept = {"exit_code": result["exit_code"], "timed_out": result["timed_out"]}
    if _size(kept) > limit:
        return 0
    if kept or normalize:
        _keep_diagnostics(result, kept, limit)
    if isinstance(result, dict) and isinstance(result.get("path"), str):
        path = result["path"]
        if _size({**kept, "path": path}) <= limit:
            kept["path"] = path
    if _size({**kept, "original_characters": len(serialized)}) <= limit:
        kept["original_characters"] = len(serialized)
    if summary and _size({**kept, "summary": summary}) <= limit:
        kept["summary"] = summary
    room = limit - _size({**kept, "preview": ""})
    if room > 0:
        kept["preview"] = _fit_text(serialized, room)
    return kept or 0


def success_observation(  # noqa: PLR0913 - output policy and call data are explicit
    call: ToolCall,
    run_id: str,
    result: JsonValue,
    started: float,
    *,
    max_output_chars: int,
    normalize_results: bool,
    artifact_store: LocalArtifactStore | None,
) -> ToolObservation:
    """Normalize a returned tool result and bound the observation size."""
    result = redact_value(result)
    serialized = json.dumps(result, ensure_ascii=False, sort_keys=True)
    summary = summarize(call.name, result) if normalize_results else ""
    status = (
        ToolStatus.TIMED_OUT
        if isinstance(result, dict) and result.get("timed_out") is True
        else ToolStatus.SUCCEEDED
    )
    if len(serialized) <= max_output_chars:
        return ToolObservation(
            call.call_id,
            call.name,
            status,
            result,
            duration_ms=(time.monotonic() - started) * 1_000,
            summary=summary,
            effective_call=sanitize_call(call),
        )
    artifacts: tuple[str, ...] = ()
    if artifact_store is not None:
        try:
            artifacts = (artifact_store.write(run_id, serialized),)
        except (OSError, ValueError):
            # The tool already executed. Never replay a side effect for lost telemetry.
            summary = (summary + " Full output unavailable.").strip()
    bounded_result = _bounded(
        result, serialized, summary, max_output_chars, normalize=normalize_results
    )
    return ToolObservation(
        call.call_id,
        call.name,
        status,
        bounded_result,
        duration_ms=(time.monotonic() - started) * 1_000,
        truncated=True,
        artifacts=artifacts,
        summary=summary,
        effective_call=sanitize_call(call),
    )
