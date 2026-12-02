"""Check the public entry point in a fresh interpreter with all extensions disabled."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.e2e
def test_scripted_cli_does_not_import_disabled_feature_implementations(tmp_path: Path) -> None:
    responses = tmp_path / "responses.json"
    responses.write_text(json.dumps([{"content": "offline complete"}]))
    program = """
import contextlib
import io
import json
import sys

from myagentrun.cli import main

stdout = io.StringIO()
with contextlib.redirect_stdout(stdout):
    try:
        main(sys.argv[1:])
    except SystemExit as exc:
        assert exc.code == 0, exc.code
result = json.loads(stdout.getvalue())
assert result["status"] == "finished"
assert result["answer"] == "offline complete"
disabled = (
    "myagentrun.runtime.skills",
    "myagentrun.runtime.memory",
    "myagentrun.adapters.memory",
    "myagentrun.adapters.mcp",
    "myagentrun.collaboration",
    "myagentrun.runtime.verification",
)
assert not (loaded := set(disabled) & sys.modules.keys()), sorted(loaded)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            program,
            "run",
            "offline",
            "--workspace",
            str(tmp_path),
            "--provider",
            "scripted",
            "--script",
            str(responses),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
        env={key: value for key, value in os.environ.items() if not key.startswith("MYAGENTRUN_")},
    )
    assert result.returncode == 0, result.stderr
