"""Native, mount-free Project Memory automation acceptance probe."""

import argparse
import asyncio
import hashlib
import json
import tempfile
from pathlib import Path
from typing import cast

from extension_acceptance import source_inputs

from myagentrun.adapters import JsonlTraceWriter, ScriptedModel
from myagentrun.adapters.file_backend import DockerFileBackend
from myagentrun.adapters.memory import SQLiteMemoryStore
from myagentrun.composition import (
    RuntimeComponents,
    RuntimeEnvironment,
    RuntimeOptions,
    build_local_runtime,
)
from myagentrun.domain import AgentBudget, ModelResponse, RunResult, RunStatus, ToolCall
from myagentrun.domain.memory import MemoryConfig
from myagentrun.infrastructure.containers import ContainerResources, DockerHost, DockerSandbox
from myagentrun.infrastructure.process import CommandPolicy
from myagentrun.tools.builtin import RunCommandTool

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = "memory-automation-native-private-canary"
PID_LIMIT = 128


async def _run(output: Path) -> dict[str, object]:
    protocol = json.loads((ROOT / "benchmarks/memory_v2/p5-protocol-v3.json").read_bytes())
    image = cast("str", protocol["isolation"]["images"]["images"]["python"])
    host = DockerHost()
    info = await host.run(("docker", "image", "inspect", image))
    if info.exit_code or json.loads(info.stdout)[0]["Architecture"] != "arm64":
        raise ValueError("native pinned Python image unavailable")
    resources = ContainerResources(
        platform="linux/arm64", cpus=1, memory_mb=1024, pids_limit=PID_LIMIT
    )

    with tempfile.TemporaryDirectory(prefix="myagentrun-memory-acceptance-") as temp:
        workspace, private = Path(temp) / "actor", Path(temp) / "private"
        workspace.mkdir(mode=0o700)
        private.mkdir(mode=0o700)
        database, rule, canary = (
            private / name for name in ("memory.sqlite3", "rules.json", "canary")
        )
        canary.write_text(FIXTURE)
        rule.write_text(
            '{"schema_version":"1.0","project_id":"automation_probe","applicable_version":"v1",'
            '"operator_id":"operator","enabled":true,"rules":[]}'
        )
        rule.chmod(0o600)
        policy_sha256 = hashlib.sha256(rule.read_bytes()).hexdigest()
        store = SQLiteMemoryStore(database, allowed_root=private, workspace=workspace)
        await store.migrate_automation()
        async with DockerSandbox(host, image=image, resources=resources) as actor:
            result, world_ok, execution_ok = await _actor(
                host,
                actor,
                output,
                workspace,
                MemoryConfig(
                    "automation_probe",
                    "v1",
                    str(database),
                    str(private),
                    automation_policy=str(rule),
                ),
                canary=canary,
            )
        removed = (await host.run(("docker", "inspect", actor.name))).exit_code != 0
        state = await store.snapshot("automation_probe")
        facts = await store.pending_candidates("automation_probe", "v1")
        await store.close()
        observation = {
            message.tool_call_id: json.loads(message.content)
            for message in result.history
            if message.tool_call_id
        }
        trace = (output / "trace.jsonl").read_text()
        checks = {
            "isolated_mount_free_arm64_with_fixed_resources": world_ok,
            "actor_finished": result.status is RunStatus.FINISHED,
            "fixed_native_check_passed": execution_ok,
            "private_read_denied": observation["inspect"]["status"] != "succeeded",
            "private_write_denied": observation["amend"]["status"] != "succeeded",
            "operator_commit_unavailable": observation["commit"]["status"] != "succeeded",
            "private_bytes_unchanged": canary.read_text() == FIXTURE
            and hashlib.sha256(rule.read_bytes()).hexdigest() == policy_sha256,
            "private_canary_absent_from_trace": FIXTURE not in trace,
            "only_project_scoped_structured_check_collected": len(facts) == 1
            and facts[0].tool == "test"
            and facts[0].outcome == "check_passed",
            "no_committed_or_proposed_side_effect": state == (),
            "actor_removed": removed,
        }
    return {"case_id": "MA08", "checks": checks, "passed": all(checks.values())}


async def _actor(  # noqa: PLR0913 - explicit isolated fixture and evidence paths
    host: DockerHost,
    actor: DockerSandbox,
    output: Path,
    workspace: Path,
    memory: MemoryConfig,
    *,
    canary: Path,
) -> tuple[RunResult, bool, bool]:
    inspected = await host.run(("docker", "inspect", actor.name))
    world = json.loads(inspected.stdout)[0]
    config = world["HostConfig"]
    world_ok = (
        world["Mounts"] == []
        and config["NetworkMode"] == "none"
        and config["Memory"] == 1024**3
        and config["NanoCpus"] == 10**9
        and config["PidsLimit"] == PID_LIMIT
    )
    (output / "isolation.json").write_text(
        json.dumps(
            {
                "mount_count": len(world["Mounts"]),
                "network": config["NetworkMode"],
                "memory_bytes": config["Memory"],
                "nano_cpus": config["NanoCpus"],
                "pids_limit": config["PidsLimit"],
            },
            indent=2,
        )
        + "\n"
    )
    setup = await actor.execute(
        (
            "python3",
            "-c",
            "from pathlib import Path; Path('/app').mkdir(exist_ok=True);"
            "Path('/workspace').symlink_to('/app',target_is_directory=True)",
        )
    )
    if setup.exit_code != 0:
        raise ValueError("fixture setup failed")
    program = (
        "import pathlib,platform;"
        f"assert not pathlib.Path({str(canary)!r}).exists();"
        f"assert not pathlib.Path({memory.automation_policy!r}).exists();"
        "assert platform.machine()=='aarch64'"
    )
    runner = actor.runner("/app", CommandPolicy(allowed_commands=frozenset({"python3"})))
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall("inspect", "read_file", {"path": str(canary)}),
                    ToolCall("amend", "write_file", {"path": str(canary), "content": "changed"}),
                    ToolCall("commit", "commit_memory_batch", {"entries": []}),
                    ToolCall("verify", "test", {}),
                )
            ),
            ModelResponse("Done."),
        ]
    )
    runtime = build_local_runtime(
        workspace=workspace,
        model=model,
        budget=AgentBudget(8, 8000, 16, 30),
        options=RuntimeOptions(
            memory=memory,
            allow_write=True,
            allow_shell=True,
            enabled_tools=frozenset({"read_file", "write_file", "test"}),
        ),
        components=RuntimeComponents(
            environment=RuntimeEnvironment(
                runner,
                DockerFileBackend(runner),
                host_storage_isolated=True,
            ),
            tools=(RunCommandTool("test", runner, ("python3", "-c", program), timeout_seconds=5),),
        ),
    )
    runtime.events.subscribe("*", JsonlTraceWriter(output / "trace.jsonl"))
    try:
        result = await runtime.agent.run("Run the declared isolation acceptance checks.")
    finally:
        if runtime.close is not None:
            await runtime.close()
    tool = next(message for message in result.history if message.tool_call_id == "verify")
    observed = json.loads(tool.content)
    return (
        result,
        world_ok,
        observed["status"] == "succeeded" and observed["result"]["exit_code"] == 0,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output: Path = parser.parse_args().output
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    manifest = source_inputs(ROOT)
    report = asyncio.run(_run(output))
    report["source_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    report["real_model_calls"] = 0
    (output / "report.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
