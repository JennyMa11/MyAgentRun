"""Pin, inspect, transfer, evaluate and dispose without requiring Docker in CI."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from myagentrun.adapters import ScriptedModel
from myagentrun.benchmark import (
    BenchmarkError,
    BenchmarkManifest,
    BenchmarkRunner,
    BenchmarkTask,
    TaskIsolation,
)
from myagentrun.commands.benchmark import task_options
from myagentrun.composition import LocalRuntime, RuntimeOptions, build_local_runtime
from myagentrun.domain import ModelResponse
from myagentrun.evaluation import ScoringEvidence
from myagentrun.infrastructure import (
    CommandPolicy,
    DockerCommandRunner,
    ProcessResult,
    WorkspaceSandbox,
)
from myagentrun.infrastructure.containers import DockerHost

_IMAGE = "sha256:" + "d" * 64
_ARGV = ("python", "-I", "-B", "check.py")


def _task(root: Path) -> BenchmarkTask:
    source, verifier = root / "source", root / "checker"
    source.mkdir()
    verifier.mkdir()
    (source / "value.txt").write_text("fixed")
    (source / "unused.txt").write_text("not submitted")
    (verifier / "check.py").write_text("raise SystemExit('never run locally')")
    return BenchmarkTask(
        "task",
        "already fixed",
        source,
        _ARGV,
        verification_overlay=verifier,
        verification_inputs=("value.txt",),
    )


def _runtime(workspace: Path, task: BenchmarkTask) -> LocalRuntime:
    return build_local_runtime(
        workspace=workspace,
        model=ScriptedModel([ModelResponse(content="done")]),
        budget=task.budget,
        options=RuntimeOptions(),
    )


def _runner(root: Path) -> BenchmarkRunner:
    return BenchmarkRunner(_runtime, root / "out", verification_allowlist=frozenset({"python"}))


def test_manifest_only_accepts_local_immutable_grader_images(tmp_path: Path) -> None:
    path = tmp_path / "suite.json"
    task: dict[str, object] = {
        "id": "repair",
        "goal": "patch file",
        "workspace": "source",
        "verification_overlay": "checker",
        "verification_inputs": ["value.txt"],
        "success_argv": list(_ARGV),
        "verification_image": _IMAGE,
    }
    path.write_text(json.dumps({"name": "test", "tasks": [task]}))
    assert BenchmarkManifest.from_file(path).tasks[0].verification_image == _IMAGE
    for tag in ["python:latest", "sha256:1234", "", f"registry/image@{_IMAGE}"]:
        task["verification_image"] = tag
        path.write_text(json.dumps({"name": "test", "tasks": [task]}))
        with pytest.raises(BenchmarkError, match="invalid benchmark manifest"):
            BenchmarkManifest.from_file(path)


@pytest.mark.asyncio
async def test_ambiguous_image_modes_fail_before_starting_an_agent(tmp_path: Path) -> None:
    task = _task(tmp_path)
    with pytest.raises(BenchmarkError, match="verification_image"):
        task_options(RuntimeOptions(sandbox_backend="docker"), task)
    with pytest.raises(BenchmarkError, match="verification_image"):
        await _runner(tmp_path).run_one(replace(task, isolation=TaskIsolation("docker")))
    for invalid in [
        replace(task, verification_image="python:latest"),
        replace(task, verification_image=_IMAGE, verification_inputs=None),
    ]:
        with pytest.raises(BenchmarkError, match="verification_image"):
            await _runner(tmp_path).run_one(invalid)
    assert not (tmp_path / "out").exists()


def _inspect_stage(stage: Path) -> None:
    files = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())
    assert files == ["check.py", "inputs/value.txt"]
    assert (stage / "inputs/value.txt").read_text() == "fixed"


class _Host:
    def __init__(self, fault: str = "") -> None:
        self.fault = fault
        self.calls: list[tuple[str, ...]] = []
        self.name = ""

    def _inspect(self) -> str:
        return json.dumps(
            [
                {
                    "Image": "wrong" if self.fault == "image" else _IMAGE,
                    "Mounts": ["/unwanted"] if self.fault == "mount" else [],
                    "Config": {"Env": ["DO_NOT_RECORD=private"]},
                    "HostConfig": {
                        "NetworkMode": "bridge" if self.fault == "network" else "none",
                        "Privileged": self.fault == "privileged",
                        "CapDrop": ["ALL"],
                        "SecurityOpt": ["no-new-privileges"],
                        "Memory": 1024**3,
                        "NanoCpus": 1_000_000_000,
                        "PidsLimit": 1 if self.fault == "limits" else 128,
                    },
                }
            ]
        )

    async def run(
        self, argv: tuple[str, ...], *, cwd: str = ".", timeout_seconds: float = 30.0
    ) -> ProcessResult:
        del cwd, timeout_seconds
        self.calls.append(argv)
        out = ""
        if argv[1] == "info":
            out = "aarch64"
        elif argv[1] == "run":
            self.name = argv[argv.index("--name") + 1]
            if self.fault == "missing":
                return ProcessResult(argv, 125, "", "not available")
        elif argv[1] == "inspect":
            assert argv[2] == self.name
            out = "[]" if self.fault == "malformed" else self._inspect()
        elif argv[1] == "cp":
            assert argv[-1] == f"{self.name}:/app"
            _inspect_stage(Path(argv[-2]))
        elif argv[1] == "exec" and argv[-1] == "check.py":
            assert argv[-len(_ARGV) :] == _ARGV
            assert argv[2:5] == ("--workdir", "/app", self.name)
            if self.fault == "timeout":
                return ProcessResult(argv, 137, "", "", timed_out=True)
            if self.fault.startswith("cancelled"):
                raise asyncio.CancelledError
            out = '{"passed":true}'
        elif argv[1] == "kill" and self.fault == "cancelled_kill":
            return ProcessResult(argv, 1, "", "could not stop")
        elif argv[1] == "rm" and self.fault in {"cleanup", "cancelled_cleanup"}:
            return ProcessResult(argv, 1, "", "not removed")
        elif argv[1] == "rm" and self.fault == "cleanup_timeout":
            return ProcessResult(argv, 0, "", "", timed_out=True)
        return ProcessResult(argv, 0, out, "")


@pytest.mark.asyncio
async def test_pinned_agent_workers_never_pull(tmp_path: Path) -> None:
    host = _Host()
    worker = DockerCommandRunner(
        WorkspaceSandbox(tmp_path), CommandPolicy(frozenset({"python"})), host, image=_IMAGE
    )
    await worker.run(("python", "-V"))
    args = host.calls[0]
    assert args[args.index("--pull") + 1] == "never"
    assert args[args.index("--network") + 1] == "none"


@pytest.mark.asyncio
async def test_receipt_records_real_isolation_before_copy_and_only_selected_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host()
    monkeypatch.setattr(DockerHost, "run", host.run)
    task = replace(_task(tmp_path), verification_image=_IMAGE)
    report = await _runner(tmp_path).run(BenchmarkManifest("frozen", "1.0", (task,)))
    (row,) = report.results
    assert row.success
    assert row.verified_success
    assert [call[1] for call in host.calls] == [
        "info",
        "run",
        "inspect",
        "exec",
        "cp",
        "exec",
        "rm",
    ]
    creation = host.calls[1]
    assert creation[creation.index("--pull") + 1] == "never"
    assert creation[creation.index("--platform") + 1] == "linux/arm64"
    assert creation[-2] == _IMAGE
    assert not {"--mount", "--volume", "-v"}.intersection(creation)
    assert host.calls[-1] == ("docker", "rm", "--force", host.name)
    receipt = row.verifier_isolation
    assert receipt
    assert receipt["mounts"] == []
    assert receipt["network"] == "none"
    assert receipt["container"] == host.name
    assert receipt["image"] == _IMAGE
    assert "DO_NOT_RECORD" not in (tmp_path / "out/results.jsonl").read_text()
    assert row.evidence_path
    assert _IMAGE in ScoringEvidence.from_file(Path(row.evidence_path)).source


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    [
        "network",
        "mount",
        "privileged",
        "limits",
        "malformed",
        "image",
        "missing",
        "cleanup",
        "cleanup_timeout",
        "timeout",
    ],
)
async def test_container_faults_never_fall_back_or_count_as_patch_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    host = _Host(fault)
    monkeypatch.setattr(DockerHost, "run", host.run)
    task = replace(_task(tmp_path), verification_image=_IMAGE)
    row = await _runner(tmp_path).run_one(task)
    assert row.status == "finished"
    assert row.verified_success is None
    assert not row.success
    assert row.failure_layer == "environment"
    if fault == "timeout":
        assert row.verification_error == "verification_timeout"
        assert host.calls[-2] == ("docker", "kill", host.name)
    else:
        assert row.verification_error == "verification_isolation_failed"
    if fault not in {"timeout", "cleanup", "cleanup_timeout"}:
        assert not any(call[1] in {"cp", "exec"} for call in host.calls)
    assert host.calls[-1] == ("docker", "rm", "--force", host.name)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["cancelled", "cancelled_kill", "cancelled_cleanup"])
async def test_cancellation_propagates_after_container_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    host = _Host(fault)
    monkeypatch.setattr(DockerHost, "run", host.run)
    task = replace(_task(tmp_path), verification_image=_IMAGE)
    next_task = replace(task, task_id="not_started")
    with pytest.raises(asyncio.CancelledError) as exc:
        await _runner(tmp_path).run(BenchmarkManifest("stop", "1.0", (task, next_task)))
    if fault != "cancelled":
        assert isinstance(exc.value.__cause__, OSError)
    assert host.calls[-2:] == [
        ("docker", "kill", host.name),
        ("docker", "rm", "--force", host.name),
    ]
    assert not (tmp_path / "out/evidence/task.json").exists()
    assert not (tmp_path / "out/traces/not_started.jsonl").exists()


@pytest.mark.asyncio
async def test_cancellation_during_removal_waits_for_owned_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host()
    removing, release, removed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def execute(
        _host: DockerHost, argv: tuple[str, ...], *, cwd: str = ".", timeout_seconds: float = 30
    ) -> ProcessResult:
        if argv[1] == "rm":
            removing.set()
            await release.wait()
            removed.set()
        return await host.run(argv, cwd=cwd, timeout_seconds=timeout_seconds)

    monkeypatch.setattr(DockerHost, "run", execute)
    task = replace(_task(tmp_path), verification_image=_IMAGE)
    run = asyncio.create_task(_runner(tmp_path).run_one(task))
    try:
        await asyncio.wait_for(removing.wait(), 3)
        run.cancel()
        await asyncio.sleep(0)
        assert not run.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert removed.is_set()
    assert host.calls[-1] == ("docker", "rm", "--force", host.name)
    assert not (tmp_path / "out/evidence/task.json").exists()
