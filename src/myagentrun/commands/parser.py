"""Argument declarations for the CLI entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from myagentrun import __version__
from myagentrun.commands.options import (
    _PROVIDERS,
    _add_common_options,
    _add_memory_automation_option,
    _add_model_options,
    _add_verification_option,
    _ProviderSelection,
)
from myagentrun.memory_cli import MEMORY_ACTIONS


def _build_parser() -> argparse.ArgumentParser:  # noqa: PLR0915 - CLI command declarations
    parser = argparse.ArgumentParser(
        prog="myagentrun",
        description="A lightweight coding-agent runtime.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("doctor", help="validate the local runtime environment")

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
    _add_common_options(chat)
    _add_model_options(chat)
    chat.set_defaults(provider="openai-compatible", allow_unpriced=True)
    chat.add_argument("--workspace", type=Path, default=Path.cwd())
    chat.add_argument("--resume", help="continue a saved run ID in this workspace")

    work = subparsers.add_parser(
        "work", help="edit workspace files and run a configured test command interactively"
    )
    _add_common_options(work)
    _add_memory_automation_option(work)
    _add_model_options(work)
    work.set_defaults(provider="openai-compatible", allow_unpriced=True)
    work.add_argument("--workspace", type=Path, default=Path.cwd())
    work.add_argument("--resume", help="continue a saved run ID in this workspace")
    work.add_argument("--session", help="continue a stable conversation ID")
    chat.add_argument("--session", help="continue a stable conversation ID")

    gui = subparsers.add_parser(
        "gui",
        help="open the frozen local browser interface",
        description="Frozen browser interface. The maintained interactive command is work.",
    )
    _add_common_options(gui)
    _add_model_options(gui)
    gui.set_defaults(provider="openai-compatible", allow_unpriced=True)
    gui.add_argument("--workspace", type=Path, default=Path.cwd())
    gui.add_argument("--resume", help="continue a saved run ID")
    gui.add_argument("--session", help="continue a stable conversation ID")
    gui.add_argument("--port", type=int, default=0, help="loopback port; default: automatic")
    gui.add_argument("--no-open", action="store_true", help="print URL without opening a browser")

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

    matrix = subparsers.add_parser(
        "matrix", help="compare 4B/8B across baseline and local-first harness"
    )
    _add_common_options(matrix)
    matrix.add_argument("manifest", type=Path)
    matrix.add_argument("--model-4b", type=Path, required=True, help="pinned local MLX snapshot")
    matrix.add_argument("--model-8b", type=Path, required=True, help="pinned local MLX snapshot")
    matrix.add_argument("--output", type=Path, default=Path("benchmark-results/local-matrix.json"))
    matrix.add_argument("--repeat", type=int, default=3)
    _add_verification_option(matrix)

    formal = subparsers.add_parser(
        "formal-study", help="resume the frozen 26-task local MLX matrix and ablation"
    )
    formal.add_argument("manifest", type=Path)
    formal.add_argument("--model-4b", type=Path, required=True)
    formal.add_argument("--model-8b", type=Path, required=True)
    formal.add_argument(
        "--output-dir", type=Path, default=Path("benchmark-results/local-formal-v1")
    )
    formal.add_argument("--phase", choices=("matrix", "ablation", "all"), default="all")
    formal.add_argument("--repeat", type=int, default=3)

    study = subparsers.add_parser("harness-study", help="check or run the frozen harness pilot")
    study.add_argument("action", choices=("check", "run", "rescore"))
    study.add_argument(
        "--protocol", type=Path, default=Path("benchmarks/harness_study/v1/protocol.json")
    )
    study.add_argument(
        "--sources", type=Path, default=Path("benchmark-results/public-lite/sources")
    )
    study.add_argument(
        "--output-dir", type=Path, default=Path("benchmark-results/harness-study/v1")
    )
    study.add_argument(
        "--image-lock",
        type=Path,
        default=Path("benchmark-results/public-lite/baseline/images.json"),
    )
    study.add_argument("--credentials-file", type=Path)
    study.add_argument("--rescore-output", type=Path)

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
        "--judge-answer", type=Path, help="score a selected answer file using gpt-6-luna"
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
    return parser
