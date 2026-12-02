"""Freeze the Lite20 source, task matrix, images and visible test commands."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from itertools import permutations
from pathlib import Path
from typing import Any

from benchmarks.swebench_context.v1 import run as sweep

from myagentrun.benchmark.hashes import frozen_tree_digest
from myagentrun.benchmark.public_swe import write_json
from myagentrun.benchmark.swebench_smoke import (
    SmokeSelection,
    configured_profile,
    grade_patch,
    record_isolation,
)
from myagentrun.domain.verification import VerificationConfig
from myagentrun.infrastructure.containers import DockerHost, DockerSandbox
from myagentrun.infrastructure.process import CommandPolicy

ARMS = ("control", "context_pruning", "verification")
VISIBLE_TESTS = {
    "django/django": (
        "python",
        "tests/runtests.py",
        "utils_tests.test_encoding",
        "--parallel",
        "1",
        "--verbosity",
        "0",
    ),
    "pallets/flask": (
        "python",
        "-m",
        "pytest",
        "-q",
        "tests/test_basic.py::test_method_route_no_methods",
    ),
    "pytest-dev/pytest": (
        "python",
        "-m",
        "pytest",
        "-q",
        "testing/test_config.py::test_get_plugin_specs_as_list",
    ),
    "sympy/sympy": ("python", "-m", "pytest", "-q", "sympy/core/tests/test_basic.py"),
}


def criterion(repo: str) -> VerificationConfig:
    """Use a fixed, public test from the checkouts in both arms."""
    return VerificationConfig(VISIBLE_TESTS[repo], "lite20-public-smoke-v1", timeout_seconds=120)


def schedule(selection: SmokeSelection) -> list[dict[str, Any]]:
    """Use the same control for two comparisons and rotate all six orderings."""

    orders = tuple(permutations(ARMS))
    return [
        {
            "instance_id": task.instance_id,
            "arm": arm,
            "status": "not_run",
            "success": None,
            "tokens": 0,
            "unknown_usage_calls": 0,
        }
        for index, task in enumerate(selection.tasks)
        for arm in orders[index % len(orders)]
    ]


def freeze_inputs(root: Path, project: Path, evaluator: Path) -> SmokeSelection:
    """Capture the actual source tree and inputs before any provider work."""
    baseline = project / "benchmark-results/swebench-lite/v1/baseline"
    if not evaluator.is_file():
        raise ValueError("independent evaluator executable is missing")
    root.mkdir(parents=True, exist_ok=False)
    snapshot = root / "reproduction"
    shutil.copytree(
        project / "src/myagentrun",
        snapshot / "src/myagentrun",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for relative in (
        "benchmarks/swebench_m3/v1/protocol.py",
        "benchmarks/swebench_m3/v1/run.py",
        "benchmarks/swebench_m3/v1/report.py",
        "benchmarks/swebench_context/v1/run.py",
        "benchmarks/swebench_context/v2/run.py",
        "benchmarks/swebench_smoke/v1/official_bridge.py",
        "myagentrun.toml",
        "uv.lock",
    ):
        destination = snapshot / relative
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(project / relative, destination)
    for origin, filename in (
        (project / "benchmarks/swebench_lite/v1/selection.json", "selection.json"),
        (baseline / "images.json", "images.json"),
    ):
        shutil.copy2(origin, root / filename)
    gates = json.loads((baseline / "gate-evidence-index.json").read_text())
    for gate in gates["tasks"]:
        for field in ("reference_report", "empty_report"):
            gate[field] = str(project / gate[field])
    write_json(root / "gate-evidence-index.json", gates)
    selection = read_selection(root)
    profile = configured_profile(snapshot / "myagentrun.toml")
    protocol = {
        "schema_version": "m3-lite20-v1",
        "frozen_at": datetime.now(UTC).isoformat(),
        "arms": ARMS,
        "selection_sha256": sweep.sha(root / "selection.json"),
        "images_sha256": sweep.sha(root / "images.json"),
        "gate_index_sha256": sweep.sha(root / "gate-evidence-index.json"),
        "reproduction_hash": frozen_tree_digest(snapshot),
        "sources": str(baseline.parent / "sources"),
        "evaluator": str(evaluator),
        "official_commit": selection.official_commit,
        "model": profile.model,
        "endpoint": profile.endpoint,
        "temperature": 0,
        "automatic_retries": False,
        "visible_test_policy": {
            repo: {"argv": argv, "sha256": criterion(repo).sha256}
            for repo, argv in VISIBLE_TESTS.items()
        },
        "nominal_tokens_per_arm": selection.total_tokens,
        "resources": {"platform": "linux/arm64", "cpus": 1, "memory_mb": 1024, "pids": 128},
        "scheduling": "one attempt per arm and case; adjacent runs with rotated order",
        "unknown_policy": "stop the sweep on unresolved model usage and keep the full denominator",
    }
    write_json(root / "protocol.json", protocol)
    (root / "protocol.sha256").write_text(sweep.sha(root / "protocol.json") + "\n")
    return selection


def read_selection(root: Path) -> SmokeSelection:
    selection = SmokeSelection.model_validate_json((root / "selection.json").read_text())
    if len(selection.tasks) != sweep.TASK_COUNT:
        raise ValueError("study requires all fixed Lite20 tasks")
    return selection


async def rehearse(root: Path, selection: SmokeSelection, protocol: dict[str, Any]) -> None:
    """Prove the public tests pass on each base and the independent grader still separates."""
    images = json.loads((root / "images.json").read_text())
    gates = json.loads((root / "gate-evidence-index.json").read_text())
    if {entry["instance_id"]: entry["image"] for entry in gates["tasks"]} != images:
        raise ValueError("reference gates do not match the pinned images")
    preflight = root / "preflight"
    for task in selection.tasks:
        directory = preflight / task.instance_id
        directory.mkdir(parents=True)
        config = criterion(task.repo)
        async with DockerSandbox(
            DockerHost(),
            image=images[task.instance_id],
            resources=sweep.RESOURCES,
        ) as box:
            await record_isolation(box, directory / "isolation.json")
            runner = box.runner("/testbed", CommandPolicy(sweep.COMMANDS))
            head = await runner.run(("git", "rev-parse", "HEAD"))
            if head.exit_code or head.stdout.strip() != task.base_commit:
                raise ValueError(f"initial repository commit mismatch: {task.instance_id}")
            result = await runner.run(config.argv, timeout_seconds=config.timeout_seconds)
        write_json(
            directory / "visible-test.json",
            {
                "argv": config.argv,
                "criterion_sha256": config.sha256,
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "stdout": result.stdout[-4000:],
                "stderr": result.stderr[-4000:],
            },
        )
        if result.exit_code or result.timed_out:
            raise ValueError(f"public test failed on the clean pinned base: {task.instance_id}")
    first = selection.tasks[0]
    sources = Path(protocol["sources"])
    empty = preflight / "empty.patch"
    empty.touch()
    for name, patch, expected in (
        ("reference", sources / "tasks" / first.instance_id / "gold.patch", True),
        ("empty", empty, False),
    ):
        verdict = await grade_patch(
            first,
            image=images[first.instance_id],
            sources=sources,
            patch=patch,
            output=preflight / name,
            evaluator=Path(protocol["evaluator"]),
            timeout_seconds=selection.verification_timeout_seconds,
        )
        if verdict is not expected:
            raise ValueError(f"independent grader rehearsal failed: {name}")
    write_json(
        root / "preflight-attestation.json",
        {
            "visible": len(selection.tasks),
            "reference": True,
            "empty": False,
            "evidence_sha256": frozen_tree_digest(preflight),
        },
    )


def verify_preflight(root: Path, selection: SmokeSelection) -> None:
    witness = json.loads((root / "preflight-attestation.json").read_text())
    if (
        witness["visible"] != len(selection.tasks)
        or witness["reference"] is not True
        or witness["empty"] is not False
        or witness["evidence_sha256"] != frozen_tree_digest(root / "preflight")
    ):
        raise ValueError("visible tests and independent grader require matching evidence")
