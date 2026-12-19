"""Allowlisted processes, openers and Git commands."""

from __future__ import annotations

import json
from typing import Literal, cast

from pydantic import BaseModel, Field

from myagentrun.domain import JsonValue, ToolDefinition
from myagentrun.infrastructure import (
    CommandDeniedError,
    ProcessRunner,
    SandboxViolationError,
    WorkspaceSandbox,
)
from myagentrun.tools.inputs import StrictInput
from myagentrun.tools.runtime import ToolError, schema_for


class ShellInput(StrictInput):
    argv: list[str] = Field(min_length=1)
    cwd: str = "."
    timeout_seconds: float = Field(default=30.0, gt=0, le=300)


class ShellTool:
    input_model = ShellInput

    def __init__(self, runner: ProcessRunner) -> None:
        self._runner = runner
        self.definition = ToolDefinition(
            "shell",
            "Run an allowlisted argv array in the workspace without a shell.",
            schema_for(self.input_model),
            side_effects=True,
            permissions=("process.exec",),
            timeout_seconds=305,
        )

    async def prepare(self, arguments: BaseModel) -> tuple[str, str]:
        args = cast("ShellInput", arguments)
        validator = getattr(self._runner, "validate", None)
        if callable(validator):
            validator(tuple(args.argv), cwd=args.cwd)
        encoded = json.dumps({"argv": args.argv, "cwd": args.cwd}, sort_keys=True)
        return encoded, encoded

    async def execute(self, arguments: BaseModel) -> JsonValue:
        args = cast("ShellInput", arguments)
        try:
            result = await self._runner.run(
                tuple(args.argv), cwd=args.cwd, timeout_seconds=args.timeout_seconds
            )
        except CommandDeniedError as exc:
            raise ToolError("command_denied", str(exc)) from exc
        except SandboxViolationError as exc:
            raise ToolError("sandbox_violation", str(exc)) from exc
        except OSError as exc:
            raise ToolError("command_failed", str(exc)) from exc
        return {
            "argv": list(result.argv),
            "exit_code": result.exit_code,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "timed_out": result.timed_out,
        }


class OpenFileInput(StrictInput):
    path: str = Field(min_length=1)


class OpenFileTool:
    input_model = OpenFileInput

    def __init__(self, sandbox: WorkspaceSandbox, runner: ProcessRunner, opener: str) -> None:
        self._sandbox = sandbox
        self._runner = runner
        self._opener = opener
        self.definition = ToolDefinition(
            "open_file",
            "Open a workspace file or directory in the system's default application.",
            schema_for(self.input_model),
            side_effects=True,
            permissions=("process.exec",),
            timeout_seconds=15,
        )

    async def execute(self, arguments: BaseModel) -> JsonValue:
        args = cast("OpenFileInput", arguments)
        try:
            resolved = self._sandbox.resolve(args.path, must_exist=True)
        except SandboxViolationError as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                try:
                    self._sandbox.resolve(args.path)
                except SandboxViolationError as denied:
                    raise ToolError("sandbox_violation", str(denied)) from denied
                raise ToolError("file_not_found", f"file not found: {args.path}") from exc
            raise ToolError("sandbox_violation", str(exc)) from exc
        try:
            self._sandbox.ensure_not_sensitive(resolved)
        except SandboxViolationError as exc:
            raise ToolError("sandbox_violation", str(exc)) from exc
        if not resolved.is_file() and not resolved.is_dir():
            raise ToolError("not_openable", f"not a file or directory: {args.path}")
        try:
            result = await self._runner.run((self._opener, str(resolved)), timeout_seconds=10)
        except CommandDeniedError as exc:
            raise ToolError("command_denied", str(exc)) from exc
        except OSError as exc:
            raise ToolError("open_failed", str(exc)) from exc
        if result.timed_out:
            raise ToolError("open_timeout", f"opening {args.path} timed out")
        if result.exit_code != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "opener exited non-zero"
            raise ToolError("open_failed", detail[:1_000])
        return {"path": args.path, "opened": True}


class GitInput(StrictInput):
    action: Literal["status", "diff"]
    paths: list[str] = Field(default_factory=list)


class GitTool:
    input_model = GitInput

    def __init__(self, runner: ProcessRunner) -> None:
        self._runner = runner
        self.definition = ToolDefinition(
            "git",
            "Inspect Git status or diff without changing repository state.",
            schema_for(self.input_model),
            permissions=("git.read",),
        )

    async def execute(self, arguments: BaseModel) -> JsonValue:
        args = cast("GitInput", arguments)
        argv = (
            ("git", "status", "--short")
            if args.action == "status"
            else ("git", "diff", "--no-ext-diff", "--", *args.paths)
        )
        try:
            result = await self._runner.run(argv)
        except CommandDeniedError as exc:
            raise ToolError("command_denied", str(exc)) from exc
        except OSError as exc:
            raise ToolError("git_failed", str(exc)) from exc
        return {"exit_code": result.exit_code, "stdout": result.stdout, "stderr": result.stderr}


class EmptyInput(StrictInput):
    pass


class RunCommandTool:
    """Expose a fixed test or build command with no model-controlled arguments."""

    input_model = EmptyInput

    def __init__(
        self,
        name: Literal["test", "build"],
        runner: ProcessRunner,
        argv: tuple[str, ...],
        *,
        cwd: str = ".",
        timeout_seconds: float = 300,
    ) -> None:
        self._runner = runner
        self._argv = argv
        self._cwd = cwd
        self._timeout = timeout_seconds
        self.definition = ToolDefinition(
            name,
            f"Run the configured {name} command.",
            schema_for(self.input_model),
            side_effects=True,
            permissions=("process.exec",),
            timeout_seconds=timeout_seconds + 5,
        )

    async def prepare(self, arguments: BaseModel) -> tuple[str, str]:
        del arguments
        validator = getattr(self._runner, "validate", None)
        if callable(validator):
            validator(self._argv, cwd=self._cwd)
        encoded = json.dumps({"argv": self._argv, "cwd": self._cwd}, sort_keys=True)
        return encoded, encoded

    async def execute(self, arguments: BaseModel) -> JsonValue:
        del arguments
        try:
            result = await self._runner.run(
                self._argv, cwd=self._cwd, timeout_seconds=self._timeout
            )
        except CommandDeniedError as exc:
            raise ToolError("command_denied", str(exc)) from exc
        except OSError as exc:
            raise ToolError("command_failed", str(exc)) from exc
        return {
            "exit_code": result.exit_code,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "timed_out": result.timed_out,
        }
