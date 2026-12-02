"""Shared command-line options."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Final

from myagentrun.adapters import (
    BUILTIN_PROFILES,
)
from myagentrun.config import DEFAULT_CONFIG_NAME

_CONTEXT_STRATEGIES: Final = (
    "budget",
    "full",
    "sliding",
    "summary",
    "summary_pruned",
    "summary_model",
    "retrieval",
    "retrieval_summary",
    "symbol",
)


_PROVIDERS: Final = ("scripted", "openai-compatible", "mlx")


def _add_verification_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--verify-command",
        action="append",
        default=[],
        help="allow one success-criterion executable; repeat as needed",
    )


def _add_memory_automation_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--memory-automation-policy",
        type=Path,
        help="operator-owned policy file outside the agent workspace",
    )


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        help=f"configuration file; defaults to ./{DEFAULT_CONFIG_NAME} when present",
    )
    parser.add_argument("--context", choices=_CONTEXT_STRATEGIES)
    parser.add_argument("--stream", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--approval-mode", choices=("ask", "configured"))
    parser.add_argument("--trust-plugin", action="append", default=[], metavar="PLUGIN_ID")
    parser.add_argument("--plugin", action="append", metavar="PLUGIN_ID")
    parser.add_argument("--context-input-budget", type=int)
    parser.add_argument("--local-first", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--progressive-tools", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--normalize-tool-results", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--error-recovery", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--profile", help="named runtime profile from [profiles.NAME]")
    parser.add_argument("--multi-agent", action=argparse.BooleanOptionalAction, default=None)
    for limit in ("agents", "parallel", "steps", "tokens", "tool-calls"):
        parser.add_argument(f"--subagent-max-{limit}", type=int)
    parser.add_argument("--subagent-max-seconds", type=float)
    parser.add_argument("--allow-write", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--allow-shell", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--sliding-window", type=int)
    parser.add_argument("--recent-messages", type=int)
    parser.add_argument("--system-prompt")
    parser.add_argument("--reflection-enabled", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--detailed-tool-feedback", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--artifact-offload", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--tool-max-retries", type=int)
    parser.add_argument("--builtin-tools", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--extra-permission", action="append", metavar="CAPABILITY")
    parser.add_argument(
        "--enabled-tools",
        nargs="*",
        metavar="TOOL",
        help="expose only these tools; an empty list disables all tools",
    )
    parser.add_argument(
        "--allow-host",
        action="append",
        default=None,
        metavar="HOST[:PORT]",
        help="authorize one network destination; repeat as needed",
    )
    parser.add_argument("--sandbox-backend", choices=("local", "docker"))
    parser.add_argument("--docker-image")
    parser.add_argument(
        "--allow-command",
        action="append",
        default=None,
        metavar="EXECUTABLE",
        help="allow one executable for shell/test/build tools; repeat as needed",
    )
    parser.add_argument(
        "--deny-tool",
        action="append",
        default=None,
        metavar="TOOL",
        help="deny one tool even when its capability is granted; repeat as needed",
    )
    parser.add_argument(
        "--test-command", metavar="COMMAND", help="fixed test command, shell-split once"
    )
    parser.add_argument(
        "--build-command", metavar="COMMAND", help="fixed build command, shell-split once"
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--max-tool-calls", type=int)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--tool-output-limit", type=int)
    parser.add_argument(
        "--phoenix",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="export OpenInference spans to a local Arize Phoenix over OTLP HTTP",
    )
    parser.add_argument(
        "--phoenix-endpoint",
        help="Phoenix base URL or full OTLP traces URL; default: http://localhost:6006",
    )
    parser.add_argument("--phoenix-project", help="Phoenix project name; default: myagentrun")
    parser.add_argument(
        "--phoenix-capture-content",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="include prompts, responses, and tool output in spans",
    )
    parser.add_argument("--input-usd-per-million", type=float)
    parser.add_argument("--output-usd-per-million", type=float)
    parser.add_argument(
        "--cached-input-usd-per-million",
        type=float,
        help="rate for prompt-cache hits; defaults to the uncached input rate",
    )


class _ProviderSelection(argparse.Action):
    """Distinguish an explicit provider choice from the backward-compatible default."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        del parser, option_string
        setattr(namespace, self.dest, values)
        namespace.provider_explicit = True


def _add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--subagent-script", type=Path, help="independent offline Sub Agent script")
    parser.add_argument(
        "--provider",
        choices=_PROVIDERS,
        default="scripted",
        action=_ProviderSelection,
    )
    parser.add_argument(
        "--model-profile",
        help=f"named provider profile: {', '.join(sorted(BUILTIN_PROFILES))}",
    )
    parser.add_argument(
        "--script", type=Path, help="JSON response script; required by the scripted provider"
    )
    parser.add_argument("--endpoint", help="Chat Completions endpoint; overrides the profile")
    parser.add_argument("--model", help="model name; overrides the profile")
    parser.add_argument("--mlx-max-output-tokens", type=int, default=1_024)
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="environment variable containing the provider API key; defaults to the profile's",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "provider chain-of-thought; defaults to the profile's setting. "
            "DeepSeek ignores temperature while thinking is on, so leaving it off "
            "is what makes temperature=0 mean anything"
        ),
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=4,
        help="attempts per model call before a transient provider error is fatal",
    )
    parser.add_argument(
        "--allow-unpriced",
        action="store_true",
        help="permit a real provider with no declared rate card; cost is then not reportable",
    )
