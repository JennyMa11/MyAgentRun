"""Private credential configuration, separate from model-visible runtime options."""

from __future__ import annotations

import json
import os
import re
import tomllib
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from myagentrun.adapters.trace import JsonlTraceWriter
from myagentrun.domain import JsonValue, ToolCall, ToolDefinition, ToolStatus
from myagentrun.infrastructure import WorkspaceSandbox
from myagentrun.infrastructure.locks import FileLease
from myagentrun.runtime import EventBus
from myagentrun.tools.runtime import PermissionPolicy, ToolRegistry, ToolRuntime, schema_for

_MAX_CONFIG_BYTES = 65_536
_KEY_NAME = re.compile(r"[A-Z][A-Z0-9_]*\Z")


class _CredentialConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    credentials: dict[str, str]


def default_credentials_path() -> Path:
    """Return the global credential file; an explicit config home must be absolute."""
    configured = os.environ.get("MYAGENTRUN_CONFIG_HOME")
    directory = Path(configured) if configured else Path.home() / ".config" / "myagentrun"
    if not directory.is_absolute():
        raise ValueError("MYAGENTRUN_CONFIG_HOME must be an absolute directory")
    return directory / "credentials.toml"


@dataclass(frozen=True, slots=True)
class CredentialSelection:
    """Credential and safe provenance; repr never exposes its value."""

    value: str | None = field(repr=False)
    source: str


class CredentialStore:
    """Resolve matching keys by source and persist explicit user entry privately."""

    def __init__(self, workspace: Path, global_path: Path) -> None:
        self._sandbox = WorkspaceSandbox(workspace)
        self.global_path = global_path
        self.workspace_path = self._sandbox.root / ".myagentrun" / "credentials.toml"

    def resolve(
        self, name: str, environ: Mapping[str, str], *, prefer_global: bool = False
    ) -> CredentialSelection:
        """Read only the selected provider key, without exporting it to os.environ."""
        self._validate_name(name)
        if value := environ.get(name, "").strip():
            return CredentialSelection(value, "environment")
        sources = ("workspace config", "global config")
        for source in reversed(sources) if prefer_global else sources:
            path: Path | None
            if source == "workspace config":
                self._check_workspace_paths()
                path = self.workspace_path
            else:
                path = self._private_path()
            if path is not None and (value := self._read(path).get(name, "").strip()):
                return CredentialSelection(value, source)
        return CredentialSelection(None, "not configured")

    async def save_global(self, name: str, key: str) -> Path:
        """Save a privately entered key outside workspaces via the Tool Runtime."""
        self._validate_name(name)
        if not key.strip():
            raise ValueError("credential must not be empty")
        destination = self._private_path()
        if destination is None:
            raise ValueError("private credential storage must be outside workspaces and Git trees")
        trace_dir = destination.parent / "traces"
        if trace_dir.is_symlink():
            raise ValueError("credential trace directory must not be a symlink")
        registry = ToolRegistry()
        registry.register(_SaveCredentialTool(self, name, key.strip()))
        bus = EventBus()
        run_id = uuid.uuid4().hex
        unsubscribe = bus.subscribe("*", JsonlTraceWriter(trace_dir / f"{run_id}.jsonl"))
        try:
            runtime = ToolRuntime(
                registry, PermissionPolicy(frozenset({"credentials.write"})), bus, max_retries=0
            )
            result = await runtime.execute(ToolCall("save-key", "save_credentials", {}), run_id, 0)
            if result.status is not ToolStatus.SUCCEEDED:
                raise ValueError("cannot save private credential configuration")
        finally:
            unsubscribe()
        return destination

    @staticmethod
    def _validate_name(name: str) -> None:
        if not _KEY_NAME.fullmatch(name):
            raise ValueError("invalid credential environment variable name")

    @staticmethod
    def _read(path: Path) -> dict[str, str]:
        try:
            if not path.exists():
                return {}
            if not path.is_file() or path.stat().st_size > _MAX_CONFIG_BYTES:
                raise ValueError("invalid credential configuration file")
            document = tomllib.loads(path.read_text(encoding="utf-8"))
            values = _CredentialConfig.model_validate(document).credentials
            for name in values:
                CredentialStore._validate_name(name)
            return values
        except (OSError, UnicodeError, ValueError):
            raise ValueError("cannot read credential configuration") from None

    def _check_workspace_paths(self) -> None:
        if self.workspace_path.parent.is_symlink() or self.workspace_path.is_symlink():
            raise ValueError("credential configuration paths must not be symlinks")
        self._sandbox.resolve(".myagentrun/credentials.toml")

    def _private_path(self) -> Path | None:
        if self.global_path.is_symlink() or self.global_path.parent.is_symlink():
            raise ValueError("private credential paths must not be symlinks")
        path = self.global_path.resolve()
        for parent in path.parents:
            if parent.exists() and parent.samefile(self._sandbox.root):
                return None
            git = parent / ".git"
            if git.exists() or git.is_symlink():
                return None
        return path

    def _save(self, name: str, key: str) -> None:
        path = self._private_path()
        if path is None:
            raise ValueError("private credential storage must be outside workspaces and Git trees")
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = path.with_suffix(".lock")
        if lock.is_symlink():
            raise ValueError("private credential lock must not be a symlink")
        lease = FileLease(lock)
        try:
            values = self._read(path)
            values[name] = key
            content = "[credentials]\n" + "".join(
                f"{variable} = {json.dumps(value, ensure_ascii=False)}\n"
                for variable, value in sorted(values.items())
            )
            if len(content.encode("utf-8")) > _MAX_CONFIG_BYTES:
                raise ValueError("credential configuration exceeds size limit")
            # The atomic replacement is created at 0600 before receiving any data.
            WorkspaceSandbox(path.parent).atomic_write(path.name, content)
        finally:
            lease.close()


class _SaveCredentialInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _SaveCredentialTool:
    """UI-only bound operation: neither arguments nor observations carry the key."""

    input_model = _SaveCredentialInput

    def __init__(self, store: CredentialStore, name: str, key: str) -> None:
        self._store = store
        self._name = name
        self._key = key
        self.definition = ToolDefinition(
            "save_credentials",
            "Save a user-entered private credential.",
            schema_for(self.input_model),
            side_effects=True,
            permissions=("credentials.write",),
        )

    async def execute(self, arguments: BaseModel) -> JsonValue:
        """Persist only the credential bound by the trusted interactive controller."""
        del arguments
        self._store._save(self._name, self._key)
        return {"saved": True}
