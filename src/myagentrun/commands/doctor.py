"""Inspect the local CLI runtime environment."""

from __future__ import annotations

import json
import platform
import shutil
import sys
from typing import Final

from myagentrun import __version__

_MINIMUM_PYTHON: Final = (3, 12)


def _doctor() -> int:
    python_ok = sys.version_info >= _MINIMUM_PYTHON
    uv_path = shutil.which("uv")
    git_path = shutil.which("git")
    healthy = python_ok and uv_path is not None and git_path is not None
    report = {
        "git": git_path,
        "myagentrun_version": __version__,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_ok": python_ok,
        "status": "ok" if healthy else "error",
        "uv": uv_path,
    }
    sys.stdout.write(f"{json.dumps(report, indent=2, sort_keys=True)}\n")
    return 0 if healthy else 1
