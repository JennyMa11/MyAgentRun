"""Public command-line entry point for MyAgentRun."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable, Coroutine, Mapping, Sequence

from myagentrun.benchmark.harness_runner import command as harness_study_command
from myagentrun.commands.benchmark import _ablation, _benchmark, _matrix
from myagentrun.commands.benchmark import task_options as task_options  # noqa: PLC0414
from myagentrun.commands.configuration import _config
from myagentrun.commands.doctor import _doctor
from myagentrun.commands.formal import _formal_study
from myagentrun.commands.interactive import _chat
from myagentrun.commands.memory import _memory
from myagentrun.commands.parser import _build_parser
from myagentrun.commands.reports import _report
from myagentrun.commands.run import _run
from myagentrun.commands.trace import _trace_analyze, _trace_diff, _trace_metrics, _trace_replay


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
    handlers: Mapping[str, Callable[[argparse.Namespace], Coroutine[None, None, int]]] = {
        "run": _run,
        "benchmark": _benchmark,
        "ablation": _ablation,
        "matrix": _matrix,
        "formal-study": _formal_study,
        "harness-study": harness_study_command,
        "memory": _memory,
    }
    try:
        if args.command in {"chat", "gui", "work"}:
            exit_code = _chat(args)
        elif args.command == "config":
            exit_code = _config(args)
        elif args.command == "report":
            exit_code = _report(args)
        elif args.command == "trace":
            trace_handlers = {
                "replay": _trace_replay,
                "diff": _trace_diff,
                "metrics": _trace_metrics,
                "analyze": _trace_analyze,
            }
            exit_code = trace_handlers[args.trace_command](args)
        else:
            handler = handlers.get(str(args.command))
            if handler is None:
                raise AssertionError(f"unhandled command: {args.command}")
            exit_code = asyncio.run(handler(args))
    except (OSError, RuntimeError, ValueError) as exc:
        sys.stderr.write(f"myagentrun: {exc}\n")
        exit_code = 2
    raise SystemExit(exit_code)
