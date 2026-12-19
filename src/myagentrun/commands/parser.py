"""Argument declarations for the CLI entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from myagentrun import __version__
from myagentrun.commands.memory_actions import MEMORY_ACTIONS
from myagentrun.commands.options import (
    _PROVIDERS,
    _add_common_options,
    _add_memory_automation_option,
    _add_model_options,
    _add_verification_option,
    _ProviderSelection,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="myagentrun",
        description="A lightweight coding-agent runtime.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("doctor", help="validate the local runtime environment")

    _add_execution(subparsers)
    _add_benchmarks(subparsers)
    _add_reports(subparsers)
    _add_configuration(subparsers)
    return parser


def _add_execution(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    run = subparsers.add_parser("run", help="run one coding-agent task")
    _add_common_options(run)
    _add_memory_automation_option(run)
    _add_model_options(run)
    run.add_argument("task", help="task given to the coding agent")
    run.add_argument("--workspace", type=Path, default=Path.cwd())
    run.add_argument("--trace", type=Path, help="JSONL trace path")
    run.add_argument(
        "--explain-trace", action="store_true", help="ask the selected model to explain the trace"
    )

    chat = subparsers.add_parser(
        "chat", help="start a legacy interactive profile; use work for repository editing"
    )
    work = subparsers.add_parser(
        "work", help="edit workspace files and run a configured test command interactively"
    )
    for command in (chat, work):
        _add_common_options(command)
        if command is work:
            _add_memory_automation_option(command)
        _add_model_options(command)
        command.set_defaults(provider="openai-compatible", allow_unpriced=True)
        command.add_argument("--workspace", type=Path, default=Path.cwd())
        command.add_argument("--resume", help="continue a saved run ID in this workspace")
        command.add_argument("--session", help="continue a stable conversation ID")


def _add_benchmarks(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    benchmark = subparsers.add_parser("benchmark", help="run a benchmark manifest")
    _add_common_options(benchmark)
    _add_model_options(benchmark)
    benchmark.add_argument("manifest", type=Path)
    benchmark.add_argument("--output", type=Path, default=Path("benchmark-results/report.json"))
    benchmark.add_argument("--markdown", type=Path, help="optional Markdown report path")
    benchmark.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="run every task this many times to expose run-to-run spread",
    )
    _add_verification_option(benchmark)
    benchmark.add_argument(
        "--verify-incomplete",
        action="store_true",
        help="grade failed and budget-exhausted runs with declared verification_inputs",
    )

    ablation = subparsers.add_parser("ablation", help="run a single-variable ablation suite")
    _add_common_options(ablation)
    _add_model_options(ablation)
    ablation.add_argument("manifest", type=Path)
    ablation.add_argument("--output", type=Path, default=Path("benchmark-results/ablation.json"))
    ablation.add_argument(
        "--suite",
        default="standard",
        help="variant suite: standard, context, tool_output, permission, local_first",
    )
    ablation.add_argument("--repeat", type=int, default=1)
    _add_verification_option(ablation)


def _add_reports(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    report = subparsers.add_parser("report", help="render a saved report with trade-off analysis")
    report.add_argument("path", type=Path, help="a benchmark or ablation JSON report")
    report.add_argument("--markdown", type=Path, help="write Markdown here instead of stdout")

    trace = subparsers.add_parser("trace", help="analyze, replay or diff recorded JSONL traces")
    trace_commands = trace.add_subparsers(dest="trace_command", required=True)
    trace_replay = trace_commands.add_parser("replay", help="reconstruct a run step by step")
    trace_replay.add_argument("path", type=Path)
    trace_replay.add_argument("--json", action="store_true", dest="as_json")
    trace_replay.add_argument("--preview-chars", type=int, default=120)
    trace_replay.add_argument("--run-id", help="inspect one Sub Agent run in a team trace")
    trace_metrics = trace_commands.add_parser(
        "metrics", help="score saved harness trajectory evidence"
    )
    trace_metrics.add_argument("path", type=Path)
    trace_metrics.add_argument("--run-id", help="select one run from a trace")
    trace_metrics.add_argument(
        "--evidence", type=Path, help="independent run-bound scoring sidecar"
    )
    trace_analyze = trace_commands.add_parser("analyze", help="diagnose a saved JSONL trace")
    trace_analyze.add_argument("path", type=Path)
    trace_analyze.add_argument("--run-id", help="select one run from a trace")
    trace_analyze.add_argument(
        "--explain", action="store_true", help="ask a model for evidence-linked hypotheses"
    )
    trace_analyze.add_argument(
        "--judge-answer", type=Path, help="score an answer file with the selected model"
    )
    trace_analyze.add_argument("--workspace", type=Path, default=Path.cwd())
    _add_model_options(trace_analyze)
    trace_analyze.set_defaults(max_attempts=1)
    trace_analyze.add_argument(
        "--evidence", type=Path, help="independent run-bound scoring sidecar"
    )
    trace_diff = trace_commands.add_parser("diff", help="compare two traces of the same task")
    trace_diff.add_argument("left", type=Path)
    trace_diff.add_argument("right", type=Path)
    trace_diff.add_argument("--left-label")
    trace_diff.add_argument("--right-label")
    trace_diff.add_argument("--json", action="store_true", dest="as_json")


def _add_configuration(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    config = subparsers.add_parser("config", help="print the effective layered configuration")
    _add_common_options(config)
    config.add_argument("--workspace", type=Path, default=Path.cwd())
    memory = subparsers.add_parser(
        "memory", help="run explicit Memory maintenance; consolidate uses a model"
    )
    memory.add_argument("memory_action", choices=tuple(MEMORY_ACTIONS))
    memory.add_argument("--config", type=Path)
    memory.add_argument("--profile")
    memory.add_argument("--workspace", type=Path, default=Path.cwd())
    memory.add_argument("--operator", required=True)
    memory.add_argument(
        "--provider", choices=_PROVIDERS, default="scripted", action=_ProviderSelection
    )
    memory.add_argument("--model-profile")
    memory.add_argument("--script", type=Path, help="offline response script for consolidate")
    memory.add_argument("--temperature", type=float, default=0.0)
    memory.add_argument("--max-attempts", type=int, default=1)
    memory.set_defaults(allow_unpriced=True)
    memory.add_argument(
        "--arguments", default="{}", help="Tool arguments as a JSON object, at most 64 KiB"
    )
