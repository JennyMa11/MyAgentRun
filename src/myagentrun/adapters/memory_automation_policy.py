"""Read an explicitly selected operator-owned policy outside the actor workspace."""

import asyncio
import os
import stat
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from myagentrun.domain import redact_text
from myagentrun.domain.memory import MemoryValidationError
from myagentrun.domain.memory_automation import MemoryAutomationPolicy, MemoryPublicationRule
from myagentrun.ports.memory import MemoryEvidenceError

_POLICY_BYTES = 64 * 1024


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class _Rule(_Record):
    rule_id: str
    version: int
    evidence_ids: list[str] = Field(min_length=1, max_length=100)
    criterion_sha256: str | None = None
    configuration_field: str | None = None


class _Policy(_Record):
    schema_version: Literal["1.0"]
    project_id: str
    applicable_version: str
    operator_id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,80}$")
    enabled: bool
    rules: list[_Rule] = Field(max_length=32)
    evidence_root: str | None = None


class PrivateMemoryPolicy:
    def __init__(self, path: Path, *, workspace: Path) -> None:
        self._path = path
        self._workspace = workspace.resolve(strict=True)

    async def read(self) -> MemoryAutomationPolicy:
        return await asyncio.to_thread(self._read)

    def _read(self) -> MemoryAutomationPolicy:
        try:
            record = _Policy.model_validate_json(self._read_bytes())
            rules = tuple(
                MemoryPublicationRule(
                    item.rule_id,
                    item.version,
                    tuple(item.evidence_ids),
                    item.criterion_sha256,
                    item.configuration_field,
                )
                for item in record.rules
            )
            if (
                len({rule.rule_id for rule in rules}) != len(rules)
                or redact_text(record.operator_id) != record.operator_id
                or (rules and record.evidence_root is None)
            ):
                raise ValueError
            root = self._private_root(record.evidence_root)
            return MemoryAutomationPolicy(
                record.project_id,
                record.applicable_version,
                record.operator_id,
                record.enabled,
                rules,
                root,
            )
        except (OSError, ValueError, ValidationError, RuntimeError, MemoryValidationError):
            raise MemoryEvidenceError("memory_automation_policy_unavailable") from None

    def _private_root(self, value: str | None) -> str | None:
        if value is None:
            return None
        name = Path(value)
        if not name.is_absolute() or ".." in name.parts:
            raise ValueError
        root = name.resolve(strict=True)
        if root.is_relative_to(self._workspace) or self._workspace.is_relative_to(root):
            raise ValueError
        info = root.stat()
        if not root.is_dir() or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o022:
            raise ValueError
        return str(root)

    def _read_bytes(self) -> bytes:
        if not self._path.is_absolute() or ".." in self._path.parts:
            raise ValueError
        parent = self._path.parent.resolve(strict=True)
        if parent.is_relative_to(self._workspace):
            raise ValueError
        descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fd = os.open(
                self._path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor
            )
            with os.fdopen(fd, "rb") as stream:
                before = os.fstat(stream.fileno())
                if (
                    not stat.S_ISREG(before.st_mode)
                    or before.st_uid != os.getuid()
                    or before.st_nlink != 1
                    or stat.S_IMODE(before.st_mode) & 0o077
                    or before.st_size > _POLICY_BYTES
                ):
                    raise ValueError
                data = stream.read(_POLICY_BYTES + 1)
                after = os.fstat(stream.fileno())
                if (
                    len(data) != before.st_size
                    or len(data) > _POLICY_BYTES
                    or before.st_mtime_ns != after.st_mtime_ns
                    or before.st_ctime_ns != after.st_ctime_ns
                    or parent != self._path.parent.resolve(strict=True)
                    or not os.path.samestat(
                        after, os.stat(self._path.name, dir_fd=descriptor, follow_symlinks=False)
                    )
                ):
                    raise ValueError
                return data
        finally:
            os.close(descriptor)
