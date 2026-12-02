"""Terminal presentation over the existing single-agent harness."""

from __future__ import annotations

import asyncio
import getpass
import shlex
import uuid
import warnings
from collections.abc import Awaitable, Callable
from pathlib import Path

from myagentrun import __version__
from myagentrun.adapters import JsonlTraceWriter, JsonSessionStore
from myagentrun.adapters.conversations import JsonConversationRepository
from myagentrun.application.conversations import fork_saved_run
from myagentrun.composition import LocalRuntime, RuntimeOptions
from myagentrun.domain import (
    AgentBudget,
    Message,
    Role,
)
from myagentrun.domain.harness import ApprovalChoice, ApprovalRequest
from myagentrun.runtime.approvals import CallbackApproval
from myagentrun.terminal import HELP_TEXT, TerminalInput
from myagentrun.terminal_budget import parse_budget
from myagentrun.terminal_tools import run_test, show_diff, show_tools
from myagentrun.turn_display import TurnDisplay, _write


class InteractiveChat:
    """A synchronous prompt over a persistent, cancellable asyncio runtime."""

    def __init__(  # noqa: PLR0913 - explicit presentation dependencies
        self,
        *,
        workspace: Path,
        runtime_factory: Callable[[], LocalRuntime],
        model_label: str,
        options: RuntimeOptions,
        cost_reportable: bool,
        resume: str | None = None,
        budget: AgentBudget | None = None,
        budget_applier: Callable[[AgentBudget], None] | None = None,
        credential_factory: Callable[[str], LocalRuntime] | None = None,
        credential_saver: Callable[[str], Awaitable[Path]] | None = None,
        credential_source: str | None = None,
        credential_required: str | None = None,
    ) -> None:
        self._workspace = workspace
        self._factory = runtime_factory
        self._model_label = model_label
        self._options = options
        self._cost_reportable = cost_reportable
        self._resume = resume
        self._budget = budget or AgentBudget()
        self._budget_applier = budget_applier
        self._credential_factory = credential_factory
        self._credential_saver = credential_saver
        self._credential_source = credential_source
        self._credential_required = credential_required
        self._runtime: LocalRuntime | None = None
        self._history: tuple[Message, ...] = ()
        self._last_run: str | None = None
        self._display = TurnDisplay()
        self._pending_test: tuple[Message, ...] = ()
        self._sessions = JsonSessionStore(workspace)
        self._runner = asyncio.Runner()
        self._terminal = TerminalInput(status_provider=self._status_line)
        self._approvals = CallbackApproval(self._approve)
        self._session_id: str | None = None
        self._conversation_repository = JsonConversationRepository(workspace)

    async def _approve(self, request: ApprovalRequest) -> ApprovalChoice:
        _write(f"  Approval required · step {request.step_id} · {request.call.name}")
        _write(request.preview)
        return await self._terminal.approve(request)

    def _bind(self, runtime: LocalRuntime) -> None:
        if self._options.approval_mode == "ask":
            binder = getattr(runtime.tools, "bind_approvals", None)
            if callable(binder):
                binder(self._approvals)

    def run(self) -> int:
        """Read tasks until EOF or /exit; failed turns leave the prompt available."""
        with self._runner:
            try:
                return self._prompt()
            finally:
                if self._runtime is not None and self._runtime.close is not None:
                    self._runner.run(self._await_callback(self._runtime.close()))

    @staticmethod
    async def _await_callback(operation: Awaitable[None]) -> None:
        await operation

    def select_session(self, session_id: str) -> None:
        """Validate a CLI-selected stable session before entering the prompt."""
        self._history = self._runner.run(self._conversation_repository.history(session_id))
        self._session_id = session_id
        self._last_run = None
        self._pending_test = ()

    def _prompt(self) -> int:
        _write(f"\nMyAgentRun {__version__} · Coding Agent\n")
        self._status()
        _write("\nType a task to begin. /help for commands; /exit to quit.\n")
        if self._resume is not None:
            self._restore(self._resume)
        while True:
            try:
                task = self._read_task()
            except EOFError:
                _write("\nGoodbye.")
                return 0
            except KeyboardInterrupt:
                _write("\nInput cleared.")
                continue
            if not task:
                continue
            if task.startswith("/"):
                if not self._command(task):
                    return 0
            else:
                self._turn(task)

    def _read_task(self) -> str:
        memory = self._options.memory
        if (
            self._runtime is not None
            and memory is not None
            and memory.automation_policy is not None
        ):
            return self._runner.run(self._terminal.read_task_async())
        return self._terminal.read_task()

    def _status(self) -> None:
        permissions = "write" if self._options.allow_write else "read-only"
        if self._options.allow_shell:
            if self._options.enabled_tools is None or "shell" in self._options.enabled_tools:
                permissions += f", shell ({', '.join(sorted(self._options.allowed_commands))})"
            else:
                permissions += ", configured commands only"
        _write(f"  Model: {self._model_label}\n  Workspace: {self._workspace}")
        if self._credential_source is not None:
            source = self._credential_source
            if self._credential_required and source == "not configured":
                source += f" (first task asks for {self._credential_required})"
            _write(f"  API Key: {source}")
        _write(f"  Permissions: {permissions}\n  Context: {self._options.context_strategy}")
        _write(f"  Session: {self._session_id or '(none)'} · Run: {self._last_run or '(none)'}")
        command = self._options.test_command
        _write(f"  Tests: {shlex.join(command) if command else '(not configured)'}")

    def _status_line(self) -> str:
        """One-line prompt toolbar: model, workspace, permissions and last turn."""
        permissions = "write" if self._options.allow_write else "read-only"
        if self._options.allow_shell:
            permissions += "+shell"
        workspace = self._workspace.name or str(self._workspace)
        return f" {self._model_label} · {workspace} · {permissions} · {self._display.last_summary}"

    def _budget_command(self, argument: str) -> None:
        if not argument:
            budget = self._budget
            _write(
                f"  Budget: {budget.max_steps} steps · {budget.max_tokens} tokens · "
                f"{budget.max_tool_calls} tool calls · {budget.max_duration_seconds:g}s"
            )
            _write("  Change: /budget KEY VALUE, keys: steps, tokens, tools, seconds")
            return
        try:
            key, raw = argument.split()
        except ValueError:
            _write("Usage: /budget KEY VALUE")
            return
        updated = parse_budget(self._budget, key, raw)
        if updated is None:
            return
        if self._budget_applier is None:
            self._budget = updated
            _write("Budget updated for display only; this runtime cannot apply it.")
            return
        try:
            self._budget_applier(updated)
            self._reset_runtime()
        except (OSError, ValueError, RuntimeError) as exc:
            _write(f"Cannot apply budget: {exc}")
            return
        self._budget = updated
        _write(
            f"Budget updated: {updated.max_steps} steps · {updated.max_tokens} tokens · "
            f"{updated.max_tool_calls} tool calls · {updated.max_duration_seconds:g}s "
            "(from the next task)"
        )

    def _reset_runtime(self) -> None:
        runtime = self._runtime
        self._runtime = None
        if runtime is not None and runtime.close is not None:
            self._runner.run(self._await_callback(runtime.close()))

    def _command(self, task: str) -> bool:  # noqa: PLR0912 - explicit user command dispatch
        command, _, argument = task.partition(" ")
        argument = argument.strip()
        if command in {"/exit", "/quit"} and not argument:
            _write("Goodbye.")
            return False
        if command == "/resume" and argument:
            self._restore(argument)
        elif command == "/session" and argument:
            try:
                self.select_session(argument)
                _write(f"Resumed session {argument}.")
            except (OSError, ValueError, RuntimeError) as exc:
                _write(f"Cannot resume session: {exc}")
        elif command == "/fork" and argument:
            self._fork(argument)
        elif command == "/budget":
            self._budget_command(argument)
        elif argument:
            _write("Unknown command or arguments. Type /help.")
        elif command == "/help":
            _write(HELP_TEXT)
        elif command == "/status":
            self._status()
        elif command == "/tools":
            show_tools(self._workspace, self._options, self._runner, self._runtime)
        elif command == "/clear":
            self._history = ()
            self._last_run = None
            self._session_id = None
            self._pending_test = ()
            _write("Conversation cleared. Workspace files are unchanged.")
        elif command == "/diff":
            self._diff()
        elif command == "/test":
            self._test()
        elif command == "/key":
            self._key()
        elif command == "/sessions":
            self._list_sessions()
        else:
            _write("Unknown command or missing argument. Type /help.")
        return True

    def _fork(self, run_id: str) -> None:
        try:
            branch = self._runner.run(
                fork_saved_run(self._conversation_repository, self._sessions, run_id)
            )
            self.select_session(branch)
            _write(f"Forked into {branch}; workspace files were not rolled back.")
        except (OSError, ValueError, RuntimeError) as exc:
            _write(f"Cannot fork: {exc}")

    def _list_sessions(self) -> None:
        try:
            summaries = self._runner.run(self._conversation_repository.list())
            for summary in summaries:
                _write(
                    f"{summary.session_id} · {summary.turn_count} turns · "
                    f"{summary.status} · {summary.title}"
                )
            for result in self._runner.run(self._sessions.list()):
                if not result.session_id:
                    _write(f"Legacy run {result.run_id} · {result.status.value}")
            if not summaries:
                _write("No stable sessions yet.")
        except (OSError, ValueError, RuntimeError) as exc:
            _write(f"Cannot list sessions: {exc}")

    def _restore(self, run_id: str) -> None:
        try:
            result = self._runner.run(self._sessions.load(run_id))
            if result is None:
                _write(f"No saved run: {run_id}")
                return
            session_id = result.session_id or None
            if session_id:
                summaries = self._runner.run(self._conversation_repository.list())
                latest = next(
                    (
                        item.latest_run_id
                        for item in summaries
                        if item.session_id == result.session_id
                    ),
                    None,
                )
                if latest != run_id:
                    session_id = self._runner.run(self._conversation_repository.fork(run_id))
            self._history = result.history
            self._last_run = result.run_id
            self._session_id = session_id
            self._pending_test = ()
            _write(f"Resumed {run_id} ({result.status.value}, {len(result.history)} messages).")
        except (OSError, ValueError, RuntimeError) as exc:
            _write(f"Cannot resume: {exc}")

    def _diff(self) -> None:
        try:
            self._runner.run(show_diff(self._workspace, self._options, self._runtime))
        except (KeyboardInterrupt, asyncio.CancelledError):
            _write("Diff cancelled.")
        except (OSError, ValueError, RuntimeError) as exc:
            _write(f"Diff unavailable: {exc}")

    def _ensure_runtime(self) -> bool:
        if self._runtime is None and self._credential_required is not None:
            _write(f"API Key missing ({self._credential_required}). Configure it to run this task.")
            if not self._key():
                return False
        try:
            if self._runtime is None:
                self._runtime = self._factory()
                self._bind(self._runtime)
                self._runtime.events.subscribe("*", self._display.on_event)
                if self._options.streaming_enabled and not self._runtime.streaming_capable:
                    _write("Model uses complete-response mode; incremental output is unavailable.")
        except (OSError, ValueError, RuntimeError) as exc:
            _write(f"Cannot start: {exc}")
            if self._credential_factory is not None:
                _write("Use /key to enter a provider key privately.")
            return False
        return True

    def _key(self) -> bool:
        if self._credential_factory is None:
            _write("Key entry is unavailable for this model. Configure its provider environment.")
            return False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                prompt = (
                    "API Key (hidden; saved to workspace credentials.toml): "
                    if self._credential_saver is not None
                    else "API Key (hidden, memory only): "
                )
                key = getpass.getpass(prompt).strip()
            if not key:
                _write("Key unchanged.")
                return False
            runtime = self._credential_factory(key)
            if runtime.initialize is not None:
                self._runner.run(self._await_callback(runtime.initialize()))
            if self._runtime is not None and self._runtime.close is not None:
                self._runner.run(self._await_callback(self._runtime.close()))
            self._bind(runtime)
            runtime.events.subscribe("*", self._display.on_event)
            self._runtime = runtime
            self._credential_required = None
            self._credential_source = "session"
            if self._credential_saver is not None:
                try:
                    path = self._runner.run(self._save_key(key))
                    self._credential_source = "workspace config"
                    _write(f"Key saved to {path}. No model request has been sent.")
                except (OSError, ValueError, RuntimeError):
                    _write(
                        "Key configured for this session, but could not be saved to the workspace."
                    )
            else:
                _write("Key configured for this session. No model request has been sent.")
            return True
        except (EOFError, KeyboardInterrupt):
            _write("Key entry cancelled.")
        except getpass.GetPassWarning:
            _write("This terminal cannot hide input. Configure the provider environment instead.")
        except (OSError, ValueError, RuntimeError):
            _write("Cannot configure the provider. Check its profile and runtime settings.")
        return False

    async def _save_key(self, key: str) -> Path:
        assert self._credential_saver is not None
        return await self._credential_saver(key)

    def _test(self) -> None:
        try:
            feedback = self._runner.run(run_test(self._workspace, self._options, self._display))
            if feedback is not None:
                self._pending_test = (feedback,)
        except (KeyboardInterrupt, asyncio.CancelledError):
            _write("Test cancelled; command cleanup completed.")
        except (OSError, ValueError, RuntimeError) as exc:
            _write(f"Test unavailable: {exc}")

    def _turn(self, task: str) -> None:
        if not self._terminal.enhanced:
            _write(f"  Request: {task}")
        if not self._ensure_runtime():
            return
        runtime = self._runtime
        assert runtime is not None
        run_id = uuid.uuid4().hex
        self._display.begin(run_id)
        trace = self._workspace / ".myagentrun" / "traces" / f"{run_id}.jsonl"
        unsubscribe = runtime.events.subscribe("*", JsonlTraceWriter(trace))
        seed = self._history
        if self._pending_test and not seed:
            seed = (Message(Role.SYSTEM, self._options.system_prompt),)
        try:
            if runtime.conversations is not None:
                if self._session_id is None and self._last_run is not None:
                    self._session_id = self._runner.run(
                        runtime.conversations.resume_run(self._last_run)
                    )
                operation = runtime.conversations.run_turn(
                    task,
                    session_id=self._session_id,
                    run_id=run_id,
                    seed=seed,
                    turn_context=self._pending_test,
                )
            else:
                operation = runtime.agent.run(
                    task, run_id=run_id, prior_history=(*seed, *self._pending_test)
                )
            result = self._runner.run(operation)
            self._history = result.history
            self._last_run = result.run_id
            self._session_id = result.session_id or None
            self._pending_test = ()
            self._display.show_result(
                result,
                cost_reportable=self._cost_reportable,
                show_verification=self._options.test_command is not None,
            )
        except (KeyboardInterrupt, asyncio.CancelledError):
            self._display.finish_stream()
            _write("\nTask cancelled. Returning to the prompt.")
            self._display.last_summary = "cancelled"
            # AgentLoop persists its cancelled state before propagating cancellation.
            self._restore(run_id)
        except (OSError, ValueError, RuntimeError) as exc:
            self._display.finish_stream()
            _write(f"Task failed: {exc}")
            self._display.last_summary = "failed"
        finally:
            self._approvals.release(run_id)
            unsubscribe()
            _write(f"  Run: {run_id}\n  Trace: {trace}\n")
