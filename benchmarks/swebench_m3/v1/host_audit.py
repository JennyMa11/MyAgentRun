"""Refresh the audited M3 checkpoint and verify its terminal attempts on this host."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tomllib
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.swebench_m3.v1.render import render

from myagentrun.benchmark.public_swe import write_json
from myagentrun.benchmark.swebench_smoke import configured_profile
from myagentrun.infrastructure.locks import FileLease


def audit_terminal_attempts(
    root: Path,
    report: dict[str, Any],
    *,
    credential: bytes,
    live_containers: set[str],
) -> list[dict[str, Any]]:
    """Check cleanup and exact credential absence for terminal rows from an audited report."""
    if not credential:
        raise ValueError("a provider credential is required for the artifact scan")
    results = []
    for row in report["results"]:
        if row["status"] in {"not_run", "running"}:
            continue
        directory = root / "runs" / row["arm"] / row["instance_id"]
        files = [p for p in directory.rglob("*") if p.is_file() and not p.is_symlink()]
        if not files:
            raise ValueError(f"terminal attempt is missing artifacts: {directory.name}")
        names = [
            json.loads(p.read_text())["container"] for p in files if p.name == "isolation.json"
        ]
        if any(name in live_containers for name in names):
            raise ValueError(f"terminal attempt left its container: {directory.name}")
        if any(credential in p.read_bytes() for p in files):
            raise ValueError(f"provider credential detected in an artifact: {directory.name}")
        results.append(
            {
                "arm": row["arm"],
                "case": row["instance_id"],
                "run_id": row["run_id"],
                "removed_containers": sorted(names),
                "files_checked": len(files),
            }
        )
    return results


def refresh(root: Path, credentials_file: Path) -> None:
    """Render one checkpoint and publish the local safety observation for the same digest."""
    with closing(FileLease(root / ".checkpoint.lock")):
        snapshot = (root / "report.json").read_bytes()
        markdown = render(root, snapshot=snapshot)
        profile = configured_profile(root / "reproduction/myagentrun.toml")
        credentials = tomllib.loads(credentials_file.read_text()).get("credentials", {})
        key = credentials.get(profile.api_key_env)
        if not isinstance(key, str) or not key.strip():
            raise ValueError("the credential for the frozen provider profile is missing")
        key = profile.api_key({profile.api_key_env: key})
        containers = subprocess.check_output(
            ["docker", "ps", "-a", "--format", "{{.Names}}"], text=True, timeout=15
        )
        results = audit_terminal_attempts(
            root,
            json.loads(snapshot),
            credential=key.encode(),
            live_containers=set(containers.splitlines()),
        )
        write_json(
            root / "checkpoint-safety.json",
            {
                "checked_at": datetime.now(UTC).isoformat(),
                "scope": "terminal attempts, Docker cleanup and exact provider credential bytes",
                "report_sha256": hashlib.sha256(snapshot).hexdigest(),
                "attempts": results,
            },
        )
        pending_markdown = root / "checkpoint.tmp"
        pending_markdown.write_text(markdown)
        pending_markdown.replace(root / "checkpoint.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--credentials-file", type=Path, required=True)
    args = parser.parse_args()
    refresh(args.root.resolve(), args.credentials_file.resolve())


if __name__ == "__main__":
    main()
