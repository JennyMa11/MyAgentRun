"""Run one coding task and report its outcome and trace."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from dataclasses import replace
from pathlib import Path

from myagentrun.adapters import (
    JsonlTraceWriter,
    MLXAdapter,
    ScriptedModel,
)
from myagentrun.commands.configuration import _resolve
from myagentrun.commands.models import _select_model
from myagentrun.commands.runtime import _compose_runtime
from myagentrun.domain import RunStatus, ToolCall
from myagentrun.evaluation import (
    TraceRun,
)
from myagentrun.evaluation.diagnostics import analyze_trace, explain_trace
from myagentrun.evaluation.inference import inference_from_trace


async def _run(args: argparse.Namespace) -> int:
    workspace = await asyncio.to_thread(Path(args.workspace).resolve, strict=True)
    resolved = await asyncio.to_thread(_resolve, args, workspace)
    selection = await asyncio.to_thread(_select_model, args, resolved)
    model = selection.model
    if model is None:
        if selection.script is None:
            msg = "--script is required for the scripted provider"
            raise ValueError(msg)
        model = ScriptedModel.from_file(selection.script)
    model_load_ms = await model.prepare() if isinstance(model, MLXAdapter) else None
    run_id = uuid.uuid4().hex
    trace_path = (
        Path(args.trace)
        if args.trace is not None
        else workspace / ".myagentrun" / "traces" / f"{run_id}.jsonl"
    )
    runtime = _compose_runtime(
        args,
        workspace,
        model,
        replace(resolved, options=replace(resolved.options, pricing=selection.pricing)),
    )
    try:
        runtime.events.subscribe("*", JsonlTraceWriter(trace_path))
        result = await runtime.agent.run(str(args.task), run_id=run_id)
        diff = await runtime.tools.execute(
            ToolCall("final-diff", "git", {"action": "diff", "paths": []}),
            run_id,
            result.steps,
        )
        diff_text = ""
        if isinstance(diff.result, dict):
            raw_stdout = diff.result.get("stdout")
            if isinstance(raw_stdout, str):
                diff_text = raw_stdout
        trace = TraceRun.from_file(trace_path, run_id=result.run_id)
        diagnostics = analyze_trace(trace)
        if args.explain_trace:
            explanation = await explain_trace(trace, diagnostics, model)
            diagnostics["model_analysis"] = {**explanation, "model": selection.label}
        output = {
            "answer": result.answer,
            "cost_usd": result.cost_usd,
            "diff": diff_text,
            "duration_ms": round(result.duration_ms, 3),
            "failure_reason": result.failure_reason,
            "latency": result.latency.to_json(),
            "inference": inference_from_trace(trace),
            "diagnostics": diagnostics,
            "model": selection.describe(),
            "model_load_ms": model_load_ms,
            "run_id": result.run_id,
            "status": result.status.value,
            "steps": result.steps,
            "tool_calls": result.tool_calls,
            "tokens": result.token_usage.total_tokens,
            "cached_input_tokens": result.token_usage.cached_input_tokens,
            "trace": str(trace_path),
        }
        sys.stdout.write(f"{json.dumps(output, indent=2, ensure_ascii=False, sort_keys=True)}\n")
        sys.stdout.flush()
        return 0 if result.status is RunStatus.FINISHED else 1
    finally:
        if runtime.close is not None:
            await runtime.close()
