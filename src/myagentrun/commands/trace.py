"""Analyze, replay, compare, and score recorded runs."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from myagentrun.adapters import (
    CredentialRedactingModel,
    ScriptedModel,
)
from myagentrun.commands.configuration import _resolve
from myagentrun.commands.models import _select_model
from myagentrun.evaluation import (
    TraceRun,
    build_replay,
    diff_traces,
)
from myagentrun.evaluation.diagnostics import analyze_trace, explain_trace, judge_answer
from myagentrun.evaluation.diff import to_markdown as diff_markdown
from myagentrun.evaluation.harness_metrics import ScoringEvidence, score_harness
from myagentrun.evaluation.replay import to_markdown as replay_markdown
from myagentrun.ports import Model

_JUDGE_MODEL = "gpt-6-luna"
_JUDGE_ANSWER_CHARS = 8_000


def _trace_replay(args: argparse.Namespace) -> int:
    trace = TraceRun.from_file(Path(args.path), run_id=args.run_id)
    if args.as_json:
        sys.stdout.write(f"{json.dumps(build_replay(trace).to_json(), indent=2, sort_keys=True)}\n")
    else:
        sys.stdout.write(
            replay_markdown(build_replay(trace), preview_chars=int(args.preview_chars))
        )
    return 0


def _trace_diff(args: argparse.Namespace) -> int:
    left = TraceRun.from_file(Path(args.left))
    right = TraceRun.from_file(Path(args.right))
    result = diff_traces(
        left,
        right,
        left_label=args.left_label or Path(args.left).stem,
        right_label=args.right_label or Path(args.right).stem,
    )
    if args.as_json:
        sys.stdout.write(f"{json.dumps(result.to_json(), indent=2, sort_keys=True)}\n")
    else:
        sys.stdout.write(diff_markdown(result))
    return 0


def _trace_model(args: argparse.Namespace) -> tuple[Model, str]:
    workspace = Path(args.workspace).resolve(strict=True)
    selection = _select_model(args, _resolve(args, workspace))
    if selection.model is not None:
        return selection.model, selection.label
    if selection.script is None:
        raise ValueError("trace model analysis requires a configured provider or response script")
    return ScriptedModel.from_file(selection.script), selection.label


def _trace_analyze(args: argparse.Namespace) -> int:
    trace = TraceRun.from_file(args.path, run_id=args.run_id)
    evidence = ScoringEvidence.from_file(args.evidence) if args.evidence else None
    report = analyze_trace(trace, evidence=evidence)
    if args.explain:
        model, label = _trace_model(args)
        explanation = asyncio.run(explain_trace(trace, report, model))
        report["model_analysis"] = {**explanation, "model": label}
    if args.judge_answer is not None:
        with args.judge_answer.open(encoding="utf-8") as handle:
            answer = handle.read(_JUDGE_ANSWER_CHARS + 1)
        if not answer.strip() or len(answer) > _JUDGE_ANSWER_CHARS:
            raise ValueError("--judge-answer must contain 1 to 8000 characters of answer text")
        judge_args = argparse.Namespace(**{**vars(args), "model": _JUDGE_MODEL})
        judge, label = _trace_model(judge_args)
        if isinstance(judge, CredentialRedactingModel):
            answer = judge.redact_input(answer)
        verified = evidence.task_success if evidence is not None else None
        score = asyncio.run(judge_answer(answer, verified_success=verified, model=judge))
        report["llm_judge"] = {**score, "model": label}
    sys.stdout.write(f"{json.dumps(report, indent=2, sort_keys=True)}\n")
    return 0


def _trace_metrics(args: argparse.Namespace) -> int:
    trace = TraceRun.from_file(Path(args.path), run_id=args.run_id)
    evidence = ScoringEvidence.from_file(args.evidence) if args.evidence else None
    report = score_harness(trace, evidence=evidence)
    sys.stdout.write(f"{json.dumps(report.to_json(), indent=2, sort_keys=True)}\n")
    return 0
