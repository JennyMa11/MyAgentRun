"""Explicit operator maintenance for project memory."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from myagentrun.adapters import (
    ScriptedModel,
)
from myagentrun.commands.configuration import _resolve
from myagentrun.commands.models import _select_model
from myagentrun.memory_cli import memory_command
from myagentrun.ports import Model


async def _memory(args: argparse.Namespace) -> int:
    workspace = await asyncio.to_thread(Path(args.workspace).resolve, strict=True)
    configured = await asyncio.to_thread(_resolve, args, workspace)
    if configured.options.memory is None:
        raise ValueError("Memory is not enabled in the explicit project configuration")

    def consolidation_model() -> Model:
        if args.script is not None:
            return ScriptedModel.from_file(args.script)
        selected = _select_model(args, configured)
        if selected.model is not None:
            return selected.model
        if selected.script is None:
            raise ValueError("consolidate requires a configured model or --script")
        return ScriptedModel.from_file(selected.script)

    return await memory_command(
        workspace=workspace,
        memory=configured.options.memory,
        operator_id=args.operator,
        action=args.memory_action,
        arguments_text=args.arguments,
        denied_tools=configured.options.denied_tools,
        output_limit=configured.options.tool_output_limit,
        model_factory=consolidation_model if args.memory_action == "consolidate" else None,
    )
