"""Public command-line entry point for MyAgentRun."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable, Coroutine, Sequence
from typing import TYPE_CHECKING

from myagentrun.commands.doctor import _doctor
from myagentrun.commands.parser import _build_parser

if TYPE_CHECKING:
    from myagentrun.commands.benchmark import task_options as task_options  # noqa: PLC0414

__all__ = ["main", "task_options"]


def __getattr__(name: str) -> object:
    if name == "task_options":
        from myagentrun.commands.benchmark import task_options  # noqa: PLC0415

        return task_options
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _async_handler(command: str) -> Callable[[argparse.Namespace], Coroutine[None, None, int]]:
    if command in {"benchmark", "ablation"}:
        from myagentrun.commands.benchmark import _ablation, _benchmark  # noqa: PLC0415

        return {"benchmark": _benchmark, "ablation": _ablation}[command]
    if command == "run":
        from myagentrun.commands.run import _run  # noqa: PLC0415

        return _run
    if command == "memory":
        from myagentrun.commands.memory import _memory  # noqa: PLC0415

        return _memory
    raise AssertionError(f"unhandled command: {command}")


def main(argv: Sequence[str] | None = None) -> None:
    """Run the MyAgentRun command-line interface."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or (
        arguments[0].startswith("--")
        and arguments[0]
        not in {
            "--help",
            "--version",
        }
    ):
        arguments.insert(0, "work")
    args = _build_parser().parse_args(arguments)
    if args.command == "doctor":
        raise SystemExit(_doctor())
    try:
        if args.command in {"chat", "work"}:
            from myagentrun.commands.interactive import _chat  # noqa: PLC0415

            exit_code = _chat(args)
        elif args.command == "config":
            from myagentrun.commands.configuration import _config  # noqa: PLC0415

            exit_code = _config(args)
        elif args.command == "report":
            from myagentrun.commands.reports import _report  # noqa: PLC0415

            exit_code = _report(args)
        elif args.command == "trace":
            from myagentrun.commands.trace import (  # noqa: PLC0415
                _trace_analyze,
                _trace_diff,
                _trace_metrics,
                _trace_replay,
            )

            trace_handlers = {
                "replay": _trace_replay,
                "diff": _trace_diff,
                "metrics": _trace_metrics,
                "analyze": _trace_analyze,
            }
            exit_code = trace_handlers[args.trace_command](args)
        else:
            exit_code = asyncio.run(_async_handler(str(args.command))(args))
    except (OSError, RuntimeError, ValueError) as exc:
        sys.stderr.write(f"myagentrun: {exc}\n")
        exit_code = 2
    raise SystemExit(exit_code)
