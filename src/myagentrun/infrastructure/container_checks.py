"""Shared checks for mount-free, native Linux benchmark workers."""

from __future__ import annotations

import json
from pathlib import Path

from myagentrun.infrastructure.containers import ContainerResources, DockerSandbox
from myagentrun.infrastructure.process import ProcessRunner


def container_limits(platform: str) -> ContainerResources:
    """Use the same resource envelope for lightweight execution and grading."""
    return ContainerResources(platform=platform, memory_mb=1024, cpus=1, pids_limit=128)


async def _checked(host: ProcessRunner, argv: tuple[str, ...]) -> str:
    result = await host.run(argv, timeout_seconds=120)
    if result.exit_code or result.timed_out:
        raise OSError("Docker check failed: " + argv[1])
    return result.stdout


async def native_platform(host: ProcessRunner) -> str:
    """Do not silently switch to an emulated benchmark environment."""
    machine = (await _checked(host, ("docker", "info", "--format", "{{.Architecture}}"))).strip()
    architecture = {"aarch64": "arm64", "arm64": "arm64", "x86_64": "amd64", "amd64": "amd64"}.get(
        machine
    )
    if architecture is None:
        raise ValueError("unsupported native Docker architecture")
    return "linux/" + architecture


async def seed_container(host: ProcessRunner, box: DockerSandbox, directory: Path) -> None:
    """Copy only the prepared directory. No host directory is mounted."""
    made = await box.execute(("mkdir", "-p", "/app"))
    if made.exit_code or made.timed_out:
        raise OSError("cannot prepare container workspace")
    await _checked(host, ("docker", "cp", str(directory) + "/.", box.name + ":/app"))


async def inspect_isolation(
    box: DockerSandbox, *, expected: ContainerResources
) -> dict[str, object]:
    """Check actual Docker state before handing over files. Do not retain inspect output."""
    raw = await _checked(box.host, ("docker", "inspect", box.name))
    try:
        (info,) = json.loads(raw)
        config = info["HostConfig"]
        image = info["Image"]
        if (
            not isinstance(image, str)
            or (box.image.startswith("sha256:") and image != box.image)
            or info["Mounts"] != []
            or config["Privileged"] is not False
            or config["NetworkMode"] != "none"
            or config["CapDrop"] != ["ALL"]
            or not isinstance(config["SecurityOpt"], list)
            or "no-new-privileges" not in config["SecurityOpt"]
            or config["Memory"] != expected.memory_mb * 1024 * 1024
            or config["NanoCpus"] != expected.cpus * 1_000_000_000
            or config["PidsLimit"] != expected.pids_limit
        ):
            raise ValueError("container isolation mismatch")
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise ValueError("actual container isolation differs from frozen protocol") from exc
    return {
        "container": box.name,
        "image": image,
        "mounts": info["Mounts"],
        "network": config["NetworkMode"],
        "privileged": config["Privileged"],
        "cap_drop": config["CapDrop"],
        "security_opt": config["SecurityOpt"],
        "memory_bytes": config["Memory"],
        "nano_cpus": config["NanoCpus"],
        "pids_limit": config["PidsLimit"],
    }
