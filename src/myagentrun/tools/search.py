"""Bounded workspace discovery, text search and symbol lookup."""

from __future__ import annotations

import ast
import fnmatch
import re
from typing import cast

from pydantic import BaseModel, Field

from myagentrun.domain import JsonValue, ToolDefinition
from myagentrun.infrastructure import (
    SandboxViolationError,
    WorkspaceSandbox,
)
from myagentrun.tools.inputs import StrictInput
from myagentrun.tools.runtime import ToolError, schema_for

_MAX_INDEXED_FILE_BYTES = 256_000
_MAX_SEARCH_FILE_BYTES = 512_000
_SKIPPED_DIRECTORIES = frozenset(
    {".git", ".myagentrun", ".minidsh", ".venv", "node_modules", "dist", "build"}
)


class SearchInput(StrictInput):
    query: str = Field(min_length=1)
    path: str = "."
    glob: str = "*"
    max_results: int = Field(default=100, ge=1, le=500)


class SearchTool:
    input_model = SearchInput

    def __init__(self, sandbox: WorkspaceSandbox) -> None:
        self._sandbox = sandbox
        self.definition = ToolDefinition(
            "search",
            "Search workspace text files for a literal string.",
            schema_for(self.input_model),
            permissions=("fs.read",),
        )

    async def execute(self, arguments: BaseModel) -> JsonValue:
        args = cast("SearchInput", arguments)
        try:
            root = self._sandbox.resolve(args.path, must_exist=True)
        except SandboxViolationError as exc:
            raise ToolError("sandbox_violation", str(exc)) from exc
        results: list[JsonValue] = []
        candidates = (root,) if root.is_file() else root.rglob("*")
        for path in candidates:
            if len(results) >= args.max_results:
                break
            if not path.is_file() or not fnmatch.fnmatch(path.name, args.glob):
                continue
            relative = path.relative_to(self._sandbox.root)
            if any(part in {".git", ".myagentrun", ".minidsh", ".venv"} for part in relative.parts):
                continue
            try:
                self._sandbox.ensure_not_sensitive(path)
                text = path.read_text(encoding="utf-8")
                for number, line in enumerate(text.splitlines(), 1):
                    if args.query in line:
                        results.append(
                            {"path": relative.as_posix(), "line": number, "text": line[:500]}
                        )
                        if len(results) >= args.max_results:
                            break
            except (OSError, UnicodeError, SandboxViolationError):
                continue
        return {"matches": results, "truncated": len(results) >= args.max_results}


class ListFilesInput(StrictInput):
    path: str = "."
    glob: str = "*"
    max_results: int = Field(default=200, ge=1, le=1_000)


class ListFilesTool:
    """Give the agent a bounded repository map before it requests file contents."""

    input_model = ListFilesInput

    def __init__(self, sandbox: WorkspaceSandbox) -> None:
        self._sandbox = sandbox
        self.definition = ToolDefinition(
            "list_files",
            "List workspace-relative file paths without contents.",
            schema_for(self.input_model),
            permissions=("fs.read",),
        )

    async def execute(self, arguments: BaseModel) -> JsonValue:
        args = cast("ListFilesInput", arguments)
        try:
            root = self._sandbox.resolve(args.path, must_exist=True)
        except SandboxViolationError as exc:
            raise ToolError("sandbox_violation", str(exc)) from exc
        candidates = (root,) if root.is_file() else root.rglob("*")
        files: list[str] = []
        truncated = False
        for path in candidates:
            if not path.is_file() or not fnmatch.fnmatch(path.name, args.glob):
                continue
            try:
                resolved = self._sandbox.resolve(path.relative_to(self._sandbox.root).as_posix())
                relative = resolved.relative_to(self._sandbox.root)
                if any(
                    part in {".git", ".myagentrun", ".minidsh", ".venv", "node_modules", "dist"}
                    for part in relative.parts
                ):
                    continue
                self._sandbox.ensure_not_sensitive(resolved)
            except (SandboxViolationError, ValueError):
                continue
            if len(files) >= args.max_results:
                truncated = True
                break
            files.append(relative.as_posix())
        return {"files": cast("list[JsonValue]", sorted(files)), "truncated": truncated}


class GrepInput(StrictInput):
    """A bounded regular-expression search that returns context, not just counts."""

    pattern: str = Field(min_length=1, max_length=512)
    path: str = "."
    glob: str = "*"
    context_lines: int = Field(default=2, ge=0, le=10)
    max_matches: int = Field(default=50, ge=1, le=200)
    case_sensitive: bool = True


class GrepTool:
    """Find a regular expression in workspace files and show the matching lines.

    ``search`` matches a literal substring and ``search_code`` only counts hits, so
    an agent that needs the surrounding code had to read the file again.  This tool
    returns the matched line plus a small, bounded context window, which is what the
    model actually needs to decide what to read next.
    """

    input_model = GrepInput

    def __init__(self, sandbox: WorkspaceSandbox) -> None:
        self._sandbox = sandbox
        self.definition = ToolDefinition(
            "grep",
            "Search workspace files with a regular expression and return matching "
            "lines with bounded context.",
            schema_for(self.input_model),
            permissions=("fs.read",),
            timeout_seconds=30.0,
        )

    async def execute(self, arguments: BaseModel) -> JsonValue:
        args = cast("GrepInput", arguments)
        try:
            expression = re.compile(args.pattern, 0 if args.case_sensitive else re.IGNORECASE)
        except re.error:
            # The pattern itself may echo user text, so only the code is reported.
            raise ToolError(
                "invalid_pattern", "the pattern is not a valid regular expression"
            ) from None
        try:
            root = self._sandbox.resolve(args.path, must_exist=True)
        except SandboxViolationError as exc:
            raise ToolError("sandbox_violation", str(exc)) from exc
        candidates = (root,) if root.is_file() else root.rglob("*")
        matches: list[JsonValue] = []
        files: list[str] = []
        truncated = False
        for path in candidates:
            if len(matches) >= args.max_matches:
                truncated = True
                break
            if not path.is_file() or not fnmatch.fnmatch(path.name, args.glob):
                continue
            relative = path.relative_to(self._sandbox.root)
            if any(part in _SKIPPED_DIRECTORIES for part in relative.parts):
                continue
            try:
                self._sandbox.ensure_not_sensitive(path)
                if path.stat().st_size > _MAX_SEARCH_FILE_BYTES:
                    continue
                text = self._sandbox.read_text(relative.as_posix())
            except (OSError, UnicodeError, SandboxViolationError):
                continue
            lines = text.splitlines()
            for number, line in enumerate(lines, 1):
                if expression.search(line) is None:
                    continue
                if len(matches) >= args.max_matches:
                    truncated = True
                    break
                first = max(1, number - args.context_lines)
                last = min(len(lines), number + args.context_lines)
                if relative.as_posix() not in files:
                    files.append(relative.as_posix())
                matches.append(
                    {
                        "path": relative.as_posix(),
                        "line": number,
                        "text": line[:500],
                        "before": [item[:300] for item in lines[first - 1 : number - 1]],
                        "after": [item[:300] for item in lines[number:last]],
                    }
                )
        return {
            "matches": matches,
            "files": cast("list[JsonValue]", files),
            "truncated": truncated,
        }


class SearchCodeInput(StrictInput):
    query: str = Field(min_length=1)
    path: str = "."
    glob: str = "*"
    max_files: int = Field(default=30, ge=1, le=200)


class SearchCodeTool:
    """Return matching file counts so the agent can inspect selected ranges."""

    input_model = SearchCodeInput

    def __init__(self, sandbox: WorkspaceSandbox) -> None:
        self._sandbox = sandbox
        self.definition = ToolDefinition(
            "search_code",
            "Search code and return candidate paths with match counts only.",
            schema_for(self.input_model),
            permissions=("fs.read",),
        )

    async def execute(self, arguments: BaseModel) -> JsonValue:
        args = cast("SearchCodeInput", arguments)
        try:
            root = self._sandbox.resolve(args.path, must_exist=True)
        except SandboxViolationError as exc:
            raise ToolError("sandbox_violation", str(exc)) from exc
        candidates = (root,) if root.is_file() else root.rglob("*")
        matches: list[dict[str, JsonValue]] = []
        truncated = False
        for path in candidates:
            if not path.is_file() or not fnmatch.fnmatch(path.name, args.glob):
                continue
            relative = path.relative_to(self._sandbox.root)
            if any(
                part in {".git", ".myagentrun", ".minidsh", ".venv", "node_modules", "dist"}
                for part in relative.parts
            ):
                continue
            try:
                if path.stat().st_size > _MAX_INDEXED_FILE_BYTES:
                    continue
                content = self._sandbox.read_text(relative.as_posix())
            except (OSError, UnicodeError, SandboxViolationError):
                continue
            count = content.count(args.query)
            if count:
                if len(matches) >= args.max_files:
                    truncated = True
                    break
                matches.append({"path": relative.as_posix(), "matches": count})
        matches.sort(key=lambda item: (-int(cast("int", item["matches"])), str(item["path"])))
        return {"candidates": cast("list[JsonValue]", matches), "truncated": truncated}


class FindSymbolInput(StrictInput):
    name: str = Field(min_length=1)
    path: str = "."
    max_results: int = Field(default=30, ge=1, le=200)


class FindSymbolTool:
    """Locate Python definitions and return their ranges without source bodies."""

    input_model = FindSymbolInput

    def __init__(self, sandbox: WorkspaceSandbox) -> None:
        self._sandbox = sandbox
        self.definition = ToolDefinition(
            "find_symbol",
            "Find Python class/function definitions by name.",
            schema_for(self.input_model),
            permissions=("fs.read",),
        )

    async def execute(self, arguments: BaseModel) -> JsonValue:
        args = cast("FindSymbolInput", arguments)
        needle = args.name.rsplit(".", 1)[-1].lower()
        try:
            root = self._sandbox.resolve(args.path, must_exist=True)
        except SandboxViolationError as exc:
            raise ToolError("sandbox_violation", str(exc)) from exc
        candidates = (root,) if root.is_file() else root.rglob("*.py")
        symbols: list[JsonValue] = []
        truncated = False
        for path in candidates:
            if not path.is_file() or path.suffix != ".py":
                continue
            relative = path.relative_to(self._sandbox.root)
            if any(part in {".git", ".myagentrun", ".minidsh", ".venv"} for part in relative.parts):
                continue
            try:
                tree = ast.parse(self._sandbox.read_text(relative.as_posix()))
            except (OSError, UnicodeError, SyntaxError, SandboxViolationError):
                continue
            for node in ast.walk(tree):
                if (
                    isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                    and needle in node.name.lower()
                ):
                    if len(symbols) >= args.max_results:
                        truncated = True
                        break
                    symbols.append(
                        {
                            "path": relative.as_posix(),
                            "name": node.name,
                            "start_line": node.lineno,
                            "end_line": node.end_lineno,
                        }
                    )
            if truncated:
                break
        return {"symbols": symbols, "truncated": truncated}
