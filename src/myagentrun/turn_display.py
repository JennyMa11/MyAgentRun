"""Plain-text progress and output sanitization for terminal sessions."""

import json
import sys

from myagentrun.domain import Event, RunResult, redact_text, redact_value


def _terminal_text(value: str) -> str:
    """Keep untrusted model/tool output from issuing terminal control commands."""
    return "".join(c for c in redact_text(value) if c in "\n\t" or c.isprintable())


def _write(value: str) -> None:
    sys.stdout.write(_terminal_text(value) + "\n")
    sys.stdout.flush()


_MILLISECONDS_PER_SECOND = 1000.0


def _format_duration(milliseconds: float) -> str:
    if milliseconds < _MILLISECONDS_PER_SECOND:
        return f"{milliseconds:.0f}ms"
    return f"{milliseconds / _MILLISECONDS_PER_SECOND:.1f}s"


class TurnDisplay:
    """Render progress and the final response for a single terminal turn."""

    def __init__(self) -> None:
        self.last_summary = "no turns yet"
        self._run_id: str | None = None
        self._stream_open = False
        self._streamed_step: int | None = None
        self._deltas: list[str] = []
        self._changed: set[str] = set()
        self._verification = "not run this turn"

    def begin(self, run_id: str) -> None:
        self._run_id = run_id
        self._deltas.clear()
        self._streamed_step = None
        self._changed.clear()
        self._verification = "not run this turn"
        self.last_summary = "running turn"

    def finish_stream(self) -> None:
        if self._stream_open:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._stream_open = False

    def show_result(
        self, result: RunResult, *, cost_reportable: bool, show_verification: bool
    ) -> None:
        self.finish_stream()
        if result.answer and (self._streamed_step, "".join(self._deltas)) != (
            result.steps,
            result.answer,
        ):
            _write(f"\nassistant > {result.answer}\n")
        if result.session_id:
            _write(f"  Session: {result.session_id}")
        if result.failure_reason:
            _write(f"  {result.status.value}: {result.failure_reason}")
        if self._changed:
            _write(f"  Changed: {', '.join(sorted(self._changed))}")
        if show_verification or self._changed:
            _write(f"  Verification: {self._verification}")
        cost = f"${result.cost_usd:.6f}" if cost_reportable else "unavailable (no rate card)"
        tokens = f"{result.token_usage.total_tokens} tokens"
        if result.unknown_usage_calls:
            tokens += " (incomplete usage)"
        self.last_summary = f"{result.status.value} · {result.steps} steps · {tokens}"
        _write(
            f"  {result.status.value} · {result.steps} steps · {result.tool_calls} tools · "
            f"{tokens} · {result.duration_ms / 1000:.1f}s · "
            f"cost {cost}"
        )

    async def on_event(self, event: Event) -> None:
        if event.data.get("tool") == "seal_memory_candidates":
            return
        if event.name == "model_text_received":
            self._stream_text(event)
            return
        if (
            event.name == "model_call_started"
            and event.run_id == self._run_id
            and event.data.get("purpose") is None
        ):
            self.finish_stream()
            self._deltas.clear()
            self._streamed_step = None
            _write(f"  Step {event.step_id} · waiting for model")
        elif event.name == "model_attempt_interrupted" and event.run_id == self._run_id:
            self.finish_stream()
            self._deltas.clear()
            self._streamed_step = None
            _write("  Model response interrupted.")
        elif event.name in {"model_call_completed", "model_call_failed"}:
            if event.run_id == self._run_id and event.data.get("purpose") is None:
                self.finish_stream()
                content = event.data.get("content")
                if (
                    event.data.get("tool_call_count")
                    and self._streamed_step != event.step_id
                    and isinstance(content, str)
                    and content
                ):
                    _write(content[:2000])
        elif event.name == "sub_agent_started":
            self.finish_stream()
            _write(f"  Sub Agent {event.data.get('name')} ({event.data.get('role')}): started")
        elif event.name == "sub_agent_finished":
            self.finish_stream()
            _write(f"  Sub Agent {event.data.get('name')}: {event.data.get('status')}")
        elif event.name == "tool_call_started":
            self.finish_stream()
            arguments = json.dumps(redact_value(event.data.get("arguments")), ensure_ascii=False)
            _write(f"  → {event.data.get('tool')} {arguments[:240]}")
        elif event.name == "tool_call_completed":
            self.tool_completed(event)
        elif event.name == "session_save_failed":
            self.finish_stream()
            _write("  Session could not be saved; this turn cannot be resumed from disk.")

    def _stream_text(self, event: Event) -> None:
        chunk = event.data.get("text")
        if event.run_id != self._run_id or not isinstance(chunk, str) or not chunk:
            return
        if not self._stream_open:
            sys.stdout.write("\nassistant > ")
            self._stream_open = True
        self._streamed_step = event.step_id
        self._deltas.append(chunk)
        sys.stdout.write(_terminal_text(chunk))
        sys.stdout.flush()

    def tool_completed(self, event: Event) -> None:
        tool = event.data.get("tool")
        result = event.data.get("result")
        status = event.data.get("status")
        error = event.data.get("error")
        duration = event.data.get("duration_ms")
        timing = (
            f" · {_format_duration(float(duration))}"
            if isinstance(duration, (int, float))
            and not isinstance(duration, bool)
            and duration >= 0
            else ""
        )
        error_details = error.get("details") if isinstance(error, dict) else None
        executed = status == "succeeded" or (
            isinstance(error_details, dict) and error_details.get("execution_succeeded") is True
        )
        if (
            event.data.get("call_id") == "workspace-instructions"
            and tool == "read_file"
            and isinstance(error, dict)
            and error.get("code") == "file_not_found"
        ):
            _write("  Project instructions: optional AGENTS.md not found.")
            return
        if tool == "test" and isinstance(result, dict) and type(result.get("exit_code")) is int:
            code = result["exit_code"]
            if result.get("timed_out") is True:
                self._verification = "timed out"
            else:
                passed = status == "succeeded" and code == 0
                self._verification = "passed" if passed else f"failed (exit {code})"
            _write(f"  ← test: {self._verification}{timing}")
            for stream in ("stdout", "stderr"):
                value = result.get(stream)
                if isinstance(value, str) and value:
                    _write(value[-4000:])
        else:
            _write(f"  ← {tool}: {status}{timing}")
            if tool == "test":
                self._verification = f"not verified ({status})"
        if executed and tool in {"patch_file", "write_file"}:
            if isinstance(result, dict) and isinstance(result.get("path"), str):
                self._changed.add(str(result["path"]))
            self._verification = "not run after the latest edit"
        if executed and tool in {"shell", "build"}:
            self._verification = "not run after the latest command"
        if isinstance(error, dict):
            _write(f"    {error.get('message', '')}")
