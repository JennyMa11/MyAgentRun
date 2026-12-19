"""Create private, complete output files below a trusted workspace directory."""

from __future__ import annotations

import os
import uuid
from contextlib import suppress
from pathlib import Path

from myagentrun.domain.session import safe_local_identifier


def write_artifact(workspace: Path, run_id: str, content: str) -> str:
    """Anchor each component to a directory descriptor, including newly created ones."""
    if not safe_local_identifier(run_id):
        raise ValueError("invalid artifact run identifier")
    if not {os.open, os.mkdir, os.rename, os.unlink} <= os.supports_dir_fd or not hasattr(
        os, "O_NOFOLLOW"
    ):
        raise OSError("private artifact writes unavailable on this platform")
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    directory = os.open(workspace, flags)
    parts = (".myagentrun", "artifacts", run_id)
    try:
        for part in parts:
            with suppress(FileExistsError):
                os.mkdir(part, 0o700, dir_fd=directory)
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        name = uuid.uuid4().hex + ".json"
        temporary = "." + name + ".tmp"
        fd = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(temporary, dir_fd=directory)
        return Path(*parts, name).as_posix()
    finally:
        os.close(directory)
