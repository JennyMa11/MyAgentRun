"""Bounded observation previews shared by deterministic and model summaries."""

import json
from dataclasses import replace

from myagentrun.domain import JsonValue, Message, Role
from myagentrun.domain.diagnostics import diagnostics

_TOOL_RESULT_PRUNE_THRESHOLD = 1_200
_DIAGNOSTIC_TAIL_CHARS = 2_000


def _tool_result_preview(message: Message, *, under_pressure: bool = False) -> tuple[Message, bool]:
    """Shorten a tool observation without changing its protocol identity."""
    if message.role is not Role.TOOL or (
        not under_pressure and len(message.content) <= _TOOL_RESULT_PRUNE_THRESHOLD
    ):
        return message, False
    try:
        body = json.loads(message.content)
    except ValueError:
        return message, False
    if not isinstance(body, dict) or not isinstance(body.get("status"), str):
        return message, False
    result = body.get("result")
    result = result if isinstance(result, dict) else {}
    status = body.get("status")
    failed = status != "succeeded" or result.get("exit_code") not in (0, None)
    preview = {
        "tool_call_id": message.tool_call_id,
        "status": status,
        "context_pruned": True,
        **{
            k: result[k]
            for k in ("exit_code", "timed_out", "start_line", "end_line")
            if k in result
        },
    }
    if isinstance(result.get("path"), str):
        preview["path"] = result["path"][:240]
    if isinstance(result.get("argv"), list):
        preview["command"] = " ".join(map(str, result["argv"]))[:240]
    if isinstance(body.get("summary"), str):
        preview["summary"] = body["summary"][:240]
    if isinstance(body.get("artifacts"), list):
        preview["artifacts"] = [ref for ref in body["artifacts"][:2] if isinstance(ref, str)]
    if failed:
        error = body.get("error")
        if isinstance(error, dict):
            for key in ("code", "message"):
                if isinstance(error.get(key), str):
                    preview[key] = error[key][:240]
        tails = {
            key: result[key][-_DIAGNOSTIC_TAIL_CHARS:]
            for key in ("stdout", "stderr")
            if isinstance(result.get(key), str)
        }
        prior = result.get("diagnostics")
        existing = (
            [line[:240] for line in prior[-2:] if isinstance(line, str)]
            if isinstance(prior, list)
            else []
        )
        recent: dict[str, JsonValue] = dict(tails)
        evidence = diagnostics(recent, limit=2) or existing
        if not evidence:
            evidence = [text.strip()[-240:] for text in tails.values() if text.strip()]
        preview["diagnostics"] = evidence
    content = json.dumps(preview, ensure_ascii=False, separators=(",", ":"))
    return (
        (replace(message, content=content), failed)
        if len(content) < len(message.content)
        else (message, False)
    )
