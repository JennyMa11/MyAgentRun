"""Isolated, assertion-based benchmark execution."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from myagentrun.adapters import JsonlTraceWriter
from myagentrun.benchmark.hashes import frozen_tree_digest
from myagentrun.benchmark.manifest import (
    BenchmarkError,
    BenchmarkManifest,
    BenchmarkTask,
    TaskIsolation,
)
from myagentrun.benchmark.memory import MemorySample
from myagentrun.benchmark.report import BenchmarkReport, TaskMetrics
from myagentrun.composition import LocalRuntime
from myagentrun.domain import Event, RunResult, RunStatus
from myagentrun.evaluation import TraceError, TraceRun, classify_failure, latency_from_trace
from myagentrun.evaluation.inference import inference_from_trace
from myagentrun.infrastructure import (
    CommandDeniedError,
    CommandPolicy,
    LocalCommandRunner,
    WorkspaceSandbox,
)

__all__ = [
    "BenchmarkError",
    "BenchmarkManifest",
    "BenchmarkReport",
    "BenchmarkRunner",
    "BenchmarkTask",
    "TaskIsolation",
    "TaskMetrics",
]


_BLOCKED_CODES = frozenset({"command_denied", "sandbox_violation"})
_FULL_SHA256_LENGTH = len("sha256:") + 64

type RuntimeFactory = Callable[[Path, BenchmarkTask], LocalRuntime]


async def _measure_run(runtime: LocalRuntime, goal: str) -> tuple[RunResult, MemorySample]:
    memory = MemorySample()
    stop_sampling = asyncio.Event()
    sampler = asyncio.create_task(memory.watch(stop_sampling))
    try:
        return await runtime.agent.run(goal), memory
    finally:
        stop_sampling.set()
        try:
            await sampler
        finally:
            if runtime.close is not None:
                await runtime.close()


@dataclass(slots=True)
class _TaskStats:
    """Harness statistics derived from the event stream of one task."""

    retries: int = 0
    retry_successes: int = 0
    permission_denied: int = 0
    unsafe_blocked: int = 0
    loop_guard_triggers: int = 0
    model_format_retries: int = 0

    async def __call__(self, event: Event) -> None:
        """Count retry, permission, and unsafe-action facts."""
        if event.name == "loop_guard_triggered":
            self.loop_guard_triggers += 1
            return
        if event.name == "model_call_completed":
            retries = event.data.get("format_retries")
            if isinstance(retries, int):
                self.model_format_retries += retries
            return
        if event.name != "tool_call_completed":
            return
        data = event.data
        attempt = data.get("attempt")
        if isinstance(attempt, int) and attempt > 1:
            self.retries += 1
            if data.get("status") == "succeeded":
                self.retry_successes += 1
        if data.get("status") == "denied":
            self.permission_denied += 1
        error = data.get("error")
        if isinstance(error, dict) and error.get("code") in _BLOCKED_CODES:
            self.unsafe_blocked += 1


class BenchmarkRunner:
    """Copy each fixture, run an agent, and verify success independently."""

    def __init__(
        self,
        runtime_factory: RuntimeFactory,
        output_directory: Path,
        *,
        verification_allowlist: frozenset[str],
        repeats: int = 1,
        model: dict[str, object] | None = None,
    ) -> None:
        if repeats < 1:
            msg = "repeats must be at least 1"
            raise BenchmarkError(msg)
        self._runtime_factory = runtime_factory
        self._output = output_directory.resolve()
        self._verification_allowlist = verification_allowlist
        self._repeats = repeats
        # The per-run label and the report-level conditions describe the same
        # model, so they are passed as one value.  Two independent parameters
        # would let a report's rows name a different model than its conditions
        # block, which is easy to introduce and hard to notice.
        label = model.get("label") if model else None
        self._model_label = str(label) if label is not None else None
        self._model = model

    async def run(self, manifest: BenchmarkManifest) -> BenchmarkReport:
        """Run tasks sequentially for deterministic local resource use.

        Repeats are interleaved per task rather than batched per sweep so that a
        transient provider incident lands inside one task's sample instead of
        correlating across the whole suite.
        """
        self._validate_manifest(manifest)
        results = [
            await self._run_task(task, run_index)
            for task in manifest.tasks
            for run_index in range(self._repeats)
        ]
        report = BenchmarkReport(
            manifest.name, manifest.schema_version, tuple(results), model=self._model
        )
        await asyncio.to_thread(self._persist_jsonl, report)
        return report

    async def run_one(self, task: BenchmarkTask, run_index: int = 0) -> TaskMetrics:
        """Execute one validated task for a durable external study scheduler."""
        self._validate_manifest(BenchmarkManifest("single", "1.0", (task,)))
        return await self._run_task(task, run_index)

    def _persist_jsonl(self, report: BenchmarkReport) -> None:
        """Write the append-only per-task results file next to the traces."""
        destination = self._output / "results.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(report.to_jsonl(), encoding="utf-8")

    def _trace_path(self, task: BenchmarkTask, run_index: int) -> Path:
        suffix = "" if run_index == 0 else f".run{run_index}"
        return self._output / "traces" / f"{task.task_id}{suffix}.jsonl"

    async def _run_task(self, task: BenchmarkTask, run_index: int = 0) -> TaskMetrics:
        with tempfile.TemporaryDirectory(prefix=f"myagentrun-{task.task_id}-") as temporary:
            workspace = Path(temporary) / "workspace"
            shutil.copytree(task.workspace, workspace, symlinks=True)
            runtime = self._runtime_factory(workspace, task)
            trace_path = self._trace_path(task, run_index)
            stats = _TaskStats()
            runtime.events.subscribe("*", JsonlTraceWriter(trace_path, truncate_on_start=True))
            runtime.events.subscribe("*", stats)
            result, memory = await _measure_run(runtime, task.goal)
            verifier_exit_code: int | None = None
            failure_type: str | None = None
            verified: bool | None = None
            if result.status is RunStatus.FINISHED:
                verified = False
                overlay_ready = True
                if task.verification_overlay is not None:
                    try:
                        _apply_overlay(task.verification_overlay, workspace)
                    except OSError:
                        # The overlay could not be laid down -- an agent that left a
                        # file where the overlay expects a directory, say.  That is a
                        # failure of this task, not of the sweep: letting it propagate
                        # would discard every result already measured.
                        overlay_ready = False
                        failure_type = "verification_overlay_failed"
                if overlay_ready:
                    try:
                        runner = LocalCommandRunner(
                            WorkspaceSandbox(workspace),
                            CommandPolicy(allowed_commands=self._verification_allowlist),
                        )
                        verification = await runner.run(
                            task.success_argv, timeout_seconds=task.timeout_seconds
                        )
                        verifier_exit_code = verification.exit_code
                        verified = verification.exit_code == 0 and not verification.timed_out
                        if verification.timed_out:
                            failure_type = "verification_timeout"
                        elif verification.exit_code != 0:
                            failure_type = "verification_failed"
                    except (CommandDeniedError, OSError):
                        failure_type = "verification_denied"
            else:
                failure_type = result.status.value
            trace = await asyncio.to_thread(_read_trace, trace_path)
            diagnosis = classify_failure(
                status=result.status.value,
                verified=verified,
                trace=trace,
                verifier_exit_code=verifier_exit_code,
                failure_reason=result.failure_reason,
            )
            latency = latency_from_trace(trace) if trace is not None else result.latency
            inference = inference_from_trace(trace)
            return TaskMetrics(
                task_id=task.task_id,
                success=result.status is RunStatus.FINISHED and verified is True,
                status=result.status.value,
                steps=result.steps,
                tokens=result.token_usage.total_tokens,
                cost_usd=result.cost_usd,
                tool_calls=result.tool_calls,
                latency_ms=result.duration_ms,
                failure_type=failure_type,
                verifier_exit_code=verifier_exit_code,
                trace_path=str(trace_path),
                category=task.category,
                repo_commit=task.repo_commit,
                seed=task.seed,
                model=self._model_label or task.model,
                retries=stats.retries,
                retry_successes=stats.retry_successes,
                permission_denied=stats.permission_denied,
                unsafe_blocked=stats.unsafe_blocked,
                run_index=run_index,
                input_tokens=result.token_usage.input_tokens,
                output_tokens=result.token_usage.output_tokens,
                cached_input_tokens=result.token_usage.cached_input_tokens,
                failure_category=diagnosis.category.value,
                failure_layer=diagnosis.layer,
                failure_reason=diagnosis.reason,
                model_ms=latency.model_ms,
                tool_ms=latency.tool_ms,
                harness_ms=latency.harness_ms,
                ttft_ms=inference["ttft_ms"],
                prefill_tokens_per_second=inference["prefill_tokens_per_second"],
                decode_tokens_per_second=inference["decode_tokens_per_second"],
                peak_memory_gb=inference["peak_memory_gb"],
                loop_guard_triggers=stats.loop_guard_triggers,
                model_format_retries=stats.model_format_retries,
                process_peak_gb=(memory.peak_bytes / 1_000_000_000)
                if memory.peak_bytes is not None
                else None,
                process_memory_source="macos_phys_footprint_v2"
                if memory.peak_bytes is not None
                else None,
                system_free_before_percent=memory.before_percent,
                system_free_after_percent=memory.after_percent,
            )

    @staticmethod
    def _validate_manifest(manifest: BenchmarkManifest) -> None:
        ids = [task.task_id for task in manifest.tasks]
        if len(ids) != len(set(ids)):
            msg = "benchmark task ids must be unique"
            raise BenchmarkError(msg)
        for task in manifest.tasks:
            if not task.workspace.is_dir():
                msg = f"benchmark workspace does not exist: {task.workspace}"
                raise BenchmarkError(msg)
            if not task.success_argv:
                msg = f"benchmark task has no success command: {task.task_id}"
                raise BenchmarkError(msg)
            # A declared overlay that is missing would silently downgrade the task to
            # "re-run the visible tests", which is exactly the weak criterion the
            # overlay exists to replace.  Fail instead of running a weaker task.
            if task.verification_overlay is not None and not task.verification_overlay.is_dir():
                msg = f"benchmark verification overlay does not exist: {task.verification_overlay}"
                raise BenchmarkError(msg)
            # Full SHA-256 pins are used by the formal study.  Older pilot suites
            # retain their short content IDs and are not silently reinterpreted.
            if (
                task.repo_commit is not None
                and len(task.repo_commit) == _FULL_SHA256_LENGTH
                and frozen_tree_digest(task.workspace) != task.repo_commit
            ):
                raise BenchmarkError(f"fixture hash mismatch: {task.task_id}")
            if (
                task.verification_commit is not None
                and len(task.verification_commit) == _FULL_SHA256_LENGTH
                and (
                    task.verification_overlay is None
                    or (frozen_tree_digest(task.verification_overlay) != task.verification_commit)
                )
            ):
                raise BenchmarkError(f"verifier hash mismatch: {task.task_id}")
            if (
                task.solution_commit is not None
                and len(task.solution_commit) == _FULL_SHA256_LENGTH
            ):
                solution_path = task.workspace.parent.parent / "solutions" / task.task_id
                if frozen_tree_digest(solution_path) != task.solution_commit:
                    raise BenchmarkError(f"solution hash mismatch: {task.task_id}")


def _apply_overlay(overlay: Path, workspace: Path) -> None:
    """Copy held-out verifier files over the workspace, after the agent has finished.

    The copy happens *after* the run so the agent cannot read or edit what it will be
    judged on, and *before* the success command so the verifier sees them.  Only
    verifier files belong in an overlay: a file the agent is expected to produce
    would be silently replaced by its own overlay entry.
    """
    shutil.copytree(overlay, workspace, dirs_exist_ok=True, symlinks=True)


def _read_trace(path: Path) -> TraceRun | None:
    """Read a trace back for derived analysis, tolerating a missing file.

    Analysis is best-effort: a trace that cannot be read must not turn a measured
    task outcome into a harness crash, so the caller falls back to in-memory metrics.
    """
    if not path.is_file():
        return None
    try:
        return TraceRun.from_file(path)
    except TraceError:
        return None
