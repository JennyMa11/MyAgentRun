"""Run trusted benchmark criteria only after the agent runtime has closed."""

from __future__ import annotations

import hashlib
import json
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath
from typing import Literal

from pydantic import BaseModel, ConfigDict

from myagentrun.adapters.scoring_evidence import ScoringBudget, ScoringEvidence, decode_evidence
from myagentrun.benchmark.hashes import frozen_tree_digest
from myagentrun.benchmark.manifest import BenchmarkError, BenchmarkTask
from myagentrun.domain import FailureCategory, RunResult, RunStatus
from myagentrun.evaluation import FailureDiagnosis, TraceRun, classify_failure
from myagentrun.infrastructure import (
    CommandDeniedError,
    CommandPolicy,
    LocalCommandRunner,
    ProcessResult,
    WorkspaceSandbox,
)
from myagentrun.infrastructure.container_checks import (
    container_limits,
    inspect_isolation,
    native_platform,
    seed_container,
)
from myagentrun.infrastructure.containers import DockerHost, DockerSandbox

type VerificationMode = Literal["workspace", "overlay", "artifacts"]

_MAX_INPUT_BYTES = 256_000  # Same per-file limit as the repository index and file worker.
_INTERRUPTED = frozenset({RunStatus.BUDGET_EXHAUSTED, RunStatus.FAILED})


@dataclass(frozen=True, slots=True)
class VerificationPlan:
    """Frozen once before the sweep, including when no verifier hash was supplied."""

    mode: VerificationMode
    overlay_digest: str | None
    verify_incomplete: bool


class _Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    passed: bool


@dataclass(frozen=True, slots=True)
class Verification:
    """One criterion outcome. Absence of a verdict is distinct from a rejected artifact."""

    mode: VerificationMode
    passed: bool | None = None
    exit_code: int | None = None
    error: str | None = None
    duration_ms: float | None = None
    source: str = ""
    isolation: dict[str, object] | None = None

    @property
    def verified_success(self) -> bool | None:
        """Visible tests count for the legacy protocol but cannot supply independent labels."""
        return None if self.mode == "workspace" else self.passed

    def diagnose(self, run: RunResult, trace: TraceRun | None) -> FailureDiagnosis:
        """Maintain the cause of interruption even when its artifact was later accepted."""
        if run.status is RunStatus.FINISHED and self.passed is None and self.error:
            return FailureDiagnosis(FailureCategory.VERIFIER_ERROR, self.error)
        return classify_failure(
            status=run.status.value,
            verified=self.passed,
            trace=trace,
            verifier_exit_code=self.exit_code,
            failure_reason=run.failure_reason,
        )

    def save_evidence(self, task: BenchmarkTask, run: RunResult, path: Path) -> str | None:
        """Bind an actual held-out check to one run, without retaining its stdout or inputs."""
        if self.mode == "workspace" or self.duration_ms is None:
            return None
        evidence = ScoringEvidence(
            run_id=run.run_id,
            case_id=task.task_id,
            source=self.source or f"benchmark.{self.mode}.v1: {self.error}",
            task_success=self.verified_success,
            budget=ScoringBudget(
                max_steps=task.budget.max_steps,
                max_tool_calls=task.budget.max_tool_calls,
                max_duration_seconds=task.budget.max_duration_seconds,
                max_tokens=task.token_allowance,
            ),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        WorkspaceSandbox(path.parent).atomic_write(
            path.name, evidence.model_dump_json(indent=2) + "\n"
        )
        return str(path)


def prepare_verification(task: BenchmarkTask, *, verify_incomplete: bool) -> VerificationPlan:
    """Reject ambiguous protocols, unsafe paths and visible verifier trees before any run."""
    task.validate_verification_backend(task.isolation.sandbox_backend)
    overlay = task.verification_overlay
    digest: str | None = None
    workspace = task.workspace.resolve()
    if overlay is not None:
        root = overlay.resolve()
        if root.is_relative_to(workspace) or workspace.is_relative_to(root):
            raise BenchmarkError("verification_overlay must be separate from the fixture")
        try:
            digest = frozen_tree_digest(root)
        except (OSError, ValueError) as exc:
            raise BenchmarkError("cannot freeze verification_overlay") from exc
    inputs = task.verification_inputs
    if inputs is None:
        if verify_incomplete:
            raise BenchmarkError("--verify-incomplete requires verification_inputs for each task")
        return VerificationPlan(
            "workspace" if overlay is None else "overlay", digest, verify_incomplete=False
        )
    if overlay is None or (overlay / "inputs").exists():
        raise BenchmarkError("verification_overlay is required and must reserve inputs/")
    sandbox = WorkspaceSandbox(workspace)
    if not inputs or len({name.casefold() for name in inputs}) != len(inputs):
        raise BenchmarkError("verification_inputs must declare unique files")
    for name in inputs:
        path = Path(name)
        if (
            not path.parts
            or path.is_absolute()
            or path.as_posix() != name
            or ".." in path.parts
            or "\\" in name
            or ":" in name
            or "\x00" in name
            or PureWindowsPath(name).drive
            or "__pycache__" in path.parts
            or any(part.casefold() == ".git" for part in path.parts)
            or path.suffix == ".pyc"
        ):
            raise BenchmarkError("verification_inputs must be canonical relative file paths")
        try:
            sandbox.ensure_model_writable(workspace / name)
        except PermissionError as exc:
            raise BenchmarkError("verification_inputs cannot expose protected files") from exc
    return VerificationPlan("artifacts", digest, verify_incomplete)


def apply_overlay(overlay: Path, destination: Path) -> None:
    """Never let an agent-controlled symlink redirect a verifier write outside the workspace."""
    if destination.is_symlink() or destination.is_junction():
        raise PermissionError("invalid verification root")
    for source in sorted(overlay.rglob("*")):
        relative = source.relative_to(overlay)
        if "__pycache__" in relative.parts:
            continue
        target = destination / relative
        if (
            source.is_symlink()
            or source.is_junction()
            or target.is_symlink()
            or target.is_junction()
        ):
            raise PermissionError("links are not permitted in verifier paths")
        if source.is_dir():
            target.mkdir(exist_ok=True)
        elif source.is_file():
            if source.suffix == ".pyc":
                continue
            # A fresh file followed by replace also avoids writing through hard links.
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                temporary = Path(handle.name)
            try:
                shutil.copy2(source, temporary)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        else:
            raise PermissionError("unsupported verification file")


def _copy_inputs(workspace: Path, destination: Path, files: tuple[str, ...]) -> str:
    """Transfer bounded regular files without following aliases or copying runtime state."""
    if workspace.is_symlink() or workspace.is_junction():
        raise PermissionError("invalid workspace")
    sandbox = WorkspaceSandbox(workspace)
    destination.mkdir()
    for name in files:
        path = sandbox.resolve(name, must_exist=True)
        sandbox.ensure_model_writable(path)
        if path != sandbox.root / name:
            raise PermissionError("aliased verification input")
        metadata = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise PermissionError("verification requires an unlinked regular file")
        with path.open("rb") as stream:
            data = stream.read(_MAX_INPUT_BYTES + 1)
        if len(data) > _MAX_INPUT_BYTES:
            raise PermissionError("verification input exceeded the file limit")
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            output.write(data)
    return frozen_tree_digest(destination)


def _interpret(result: ProcessResult, mode: VerificationMode) -> Verification:
    if result.timed_out:
        return Verification(mode, exit_code=result.exit_code, error="verification_timeout")
    if result.exit_code < 0 or (mode == "artifacts" and result.exit_code != 0):
        return Verification(mode, exit_code=result.exit_code, error="verification_error")
    if mode != "artifacts":
        return Verification(mode, result.exit_code == 0, result.exit_code)
    try:
        verdict = _Verdict.model_validate(decode_evidence(result.stdout))
    except (ValueError, RecursionError):
        return Verification(mode, exit_code=result.exit_code, error="verification_invalid_result")
    return Verification(mode, verdict.passed, result.exit_code)


def _stage_overlay(overlay: Path, destination: Path, plan: VerificationPlan) -> str | None:
    """Return an explicit cause if the exact declared verifier cannot be installed."""
    try:
        if frozen_tree_digest(overlay) != plan.overlay_digest:
            return "verification_changed"
        apply_overlay(overlay, destination)
        if plan.mode == "artifacts" and frozen_tree_digest(destination) != plan.overlay_digest:
            return "verification_changed"
    except (OSError, ValueError):
        return "verification_overlay_failed"
    return None


async def _isolated_check(
    task: BenchmarkTask, image: str, directory: Path, policy: CommandPolicy
) -> Verification:
    """Use one disposable container. Never retry on the host if isolation fails."""
    host = DockerHost()
    try:
        resources = container_limits(await native_platform(host))
        async with DockerSandbox(host, image=image, resources=resources) as box:
            receipt = await inspect_isolation(box, expected=resources)
            await seed_container(host, box, directory)
            process = await box.runner("/app", policy).run(
                task.success_argv, timeout_seconds=task.timeout_seconds
            )
    except (OSError, ValueError):
        return Verification("artifacts", error="verification_isolation_failed")
    return replace(_interpret(process, "artifacts"), isolation=receipt)


async def _check(
    task: BenchmarkTask,
    workspace: Path,
    directory: Path,
    plan: VerificationPlan,
    allowlist: frozenset[str],
) -> Verification:
    mode = plan.mode
    policy = CommandPolicy(allowed_commands=allowlist)
    try:
        policy.validate(task.success_argv)
    except CommandDeniedError:
        return Verification(mode, error="verification_denied")

    command_hash = hashlib.sha256(json.dumps(task.success_argv).encode()).hexdigest()
    source = f"benchmark.{mode}.v1 command=sha256:{command_hash}"
    if task.verification_image is not None:
        source += f" image={task.verification_image}"
    if task.verification_overlay is not None:
        source += f" verifier={plan.overlay_digest}"
        if error := _stage_overlay(task.verification_overlay, directory, plan):
            return Verification(mode, error=error, source=source)
    if task.verification_inputs is not None:
        try:
            inputs = _copy_inputs(workspace, directory / "inputs", task.verification_inputs)
            source += f" inputs={inputs}"
        except (OSError, ValueError, RuntimeError):
            return Verification(mode, error="verification_input_failed", source=source)
    if task.verification_image is not None:
        result = await _isolated_check(task, task.verification_image, directory, policy)
    else:
        try:
            runner = LocalCommandRunner(WorkspaceSandbox(directory), policy)
            process = await runner.run(task.success_argv, timeout_seconds=task.timeout_seconds)
        except CommandDeniedError:
            return Verification(mode, error="verification_denied", source=source)
        except (OSError, ValueError):
            return Verification(mode, error="verification_error", source=source)
        result = _interpret(process, mode)
    return replace(result, source=source)


async def verify_task(
    task: BenchmarkTask,
    workspace: Path,
    status: RunStatus,
    *,
    allowlist: frozenset[str],
    plan: VerificationPlan,
) -> Verification:
    """Keep verifier timing separate from the agent budget and propagate caller cancellation."""
    mode = plan.mode
    if status is not RunStatus.FINISHED and not (
        plan.verify_incomplete and mode == "artifacts" and status in _INTERRUPTED
    ):
        return Verification(
            mode, error="cancelled" if status is RunStatus.CANCELLED else "not_requested"
        )

    started = time.monotonic()
    if mode == "artifacts":
        with tempfile.TemporaryDirectory(prefix="myagentrun-grader-") as temporary:
            result = await _check(task, workspace, Path(temporary), plan, allowlist)
    else:
        result = await _check(task, workspace, workspace, plan, allowlist)
    return replace(result, duration_ms=(time.monotonic() - started) * 1000)
