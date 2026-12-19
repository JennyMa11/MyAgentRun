"""Workspace file reads, write previews and atomic edits."""

from __future__ import annotations

import difflib
from typing import cast

from pydantic import BaseModel, Field

from myagentrun.domain import JsonValue, ToolDefinition
from myagentrun.infrastructure import (
    SandboxViolationError,
    WorkspaceSandbox,
)
from myagentrun.tools.inputs import StrictInput
from myagentrun.tools.runtime import ToolError, schema_for


def _preview(path: str, original: str, updated: str) -> str:
    return "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=path,
            tofile=path,
        )
    )


class ReadFileInput(StrictInput):
    path: str = Field(min_length=1)
    start_line: int = Field(default=1, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    max_chars: int = Field(default=20_000, ge=1, le=200_000)


class ReadFileTool:
    input_model = ReadFileInput

    def __init__(self, sandbox: WorkspaceSandbox) -> None:
        self._sandbox = sandbox
        self.definition = ToolDefinition(
            "read_file",
            "Read a bounded UTF-8 file segment from the workspace.",
            schema_for(self.input_model),
            version="1.1.0",
            permissions=("fs.read",),
        )

    async def execute(self, arguments: BaseModel) -> JsonValue:
        args = cast("ReadFileInput", arguments)
        try:
            lines = self._sandbox.read_text(args.path).splitlines()
        except SandboxViolationError as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                # Check confinement even when strict resolution stopped at a missing path.
                try:
                    self._sandbox.resolve(args.path)
                except SandboxViolationError as denied:
                    raise ToolError("sandbox_violation", str(denied)) from denied
                raise ToolError("file_not_found", f"file not found: {args.path}") from exc
            raise ToolError("sandbox_violation", str(exc)) from exc
        except (OSError, UnicodeError) as exc:
            raise ToolError("read_failed", str(exc)) from exc
        end = args.end_line or len(lines)
        if end < args.start_line:
            raise ToolError("invalid_range", "end_line must be greater than or equal to start_line")
        content = "\n".join(lines[args.start_line - 1 : end])
        return {
            "path": args.path,
            "start_line": args.start_line,
            "end_line": min(end, len(lines)),
            "content": content[: args.max_chars],
            "truncated": len(content) > args.max_chars,
        }


class WriteFileInput(StrictInput):
    path: str = Field(min_length=1)
    content: str
    overwrite: bool = False


class WriteFileTool:
    input_model = WriteFileInput

    def __init__(self, sandbox: WorkspaceSandbox) -> None:
        self._sandbox = sandbox
        self.definition = ToolDefinition(
            "write_file",
            "Create a UTF-8 file atomically; overwrite requires an explicit flag.",
            schema_for(self.input_model),
            side_effects=True,
            permissions=("fs.write",),
        )

    async def prepare(self, arguments: BaseModel) -> tuple[str, str]:
        args = cast("WriteFileInput", arguments)
        destination = self._sandbox.resolve(args.path)
        self._sandbox.ensure_model_writable(destination)
        if destination.exists() and not args.overwrite:
            raise ToolError("file_exists", "file exists and overwrite is false")
        old = self._sandbox.read_text(args.path) if destination.exists() else ""
        preview = _preview(args.path, old, args.content)
        return str(destination), preview or f"Write {args.path}"

    async def execute(self, arguments: BaseModel) -> JsonValue:
        args = cast("WriteFileInput", arguments)
        try:
            destination = self._sandbox.resolve(args.path)
            self._sandbox.ensure_model_writable(destination)
            if destination.exists() and not args.overwrite:
                raise ToolError("file_exists", "file exists and overwrite is false")
            self._sandbox.atomic_write(args.path, args.content)
        except SandboxViolationError as exc:
            raise ToolError("sandbox_violation", str(exc)) from exc
        except OSError as exc:
            raise ToolError("write_failed", str(exc)) from exc
        return {"path": args.path, "bytes_written": len(args.content.encode())}


class PatchFileInput(StrictInput):
    path: str = Field(min_length=1)
    expected: str = Field(min_length=1)
    replacement: str
    occurrence: int | None = Field(default=None, ge=1)


class PatchFileTool:
    input_model = PatchFileInput

    def __init__(self, sandbox: WorkspaceSandbox) -> None:
        self._sandbox = sandbox
        self.definition = ToolDefinition(
            "patch_file",
            "Atomically replace one exact text occurrence in a workspace file.",
            schema_for(self.input_model),
            side_effects=True,
            permissions=("fs.write",),
        )

    async def prepare(self, arguments: BaseModel) -> tuple[str, str]:
        args = cast("PatchFileInput", arguments)
        path = self._sandbox.resolve(args.path, must_exist=True)
        self._sandbox.ensure_model_writable(path)
        original = self._sandbox.read_text(args.path)
        updated, _ = self._updated(original, args)
        preview = _preview(args.path, original, updated)
        return str(path), preview

    @staticmethod
    def _updated(original: str, args: PatchFileInput) -> tuple[str, int]:
        count = original.count(args.expected)
        if count == 0:
            raise ToolError("patch_mismatch", "expected text was not found")
        if args.occurrence is None:
            if count != 1:
                raise ToolError(
                    "patch_ambiguous", f"expected text occurs {count} times; specify occurrence"
                )
            return original.replace(args.expected, args.replacement, 1), 1
        if args.occurrence > count:
            raise ToolError("patch_mismatch", "requested occurrence does not exist")
        position = -len(args.expected)
        for _ in range(args.occurrence):
            position = original.find(args.expected, position + len(args.expected))
        updated = original[:position] + args.replacement + original[position + len(args.expected) :]
        return updated, args.occurrence

    async def execute(self, arguments: BaseModel) -> JsonValue:
        args = cast("PatchFileInput", arguments)
        try:
            self._sandbox.ensure_model_writable(self._sandbox.resolve(args.path))
            original = self._sandbox.read_text(args.path)
            updated, replaced = self._updated(original, args)
            self._sandbox.atomic_write(args.path, updated)
        except ToolError:
            raise
        except SandboxViolationError as exc:
            raise ToolError("sandbox_violation", str(exc)) from exc
        except (OSError, UnicodeError) as exc:
            raise ToolError("patch_failed", str(exc)) from exc
        return {"path": args.path, "occurrence": replaced, "bytes_written": len(updated.encode())}
