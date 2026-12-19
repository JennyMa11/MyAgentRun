"""Evidence for visible, pre-finish checks, independent of any held-out verdict."""

from myagentrun.domain import JsonValue
from myagentrun.domain.workspace import EDIT_TOOLS
from myagentrun.evaluation.tracefile import TraceRecord, TraceRun

_VERDICTS = ("failed", "passed", "error")


def _same_check(previous: TraceRecord, current: TraceRecord) -> bool:
    before = previous.data.get("attempt")
    after = current.data.get("attempt")
    if (
        previous.run_id != current.run_id
        or previous.step_id >= current.step_id
        or type(before) is not int
        or type(after) is not int
        or before < 1
        or before + 1 != after
    ):
        return False
    for key in ("criterion_version", "command_sha256"):
        value = previous.data.get(key)
        if not isinstance(value, str) or not value or current.data.get(key) != value:
            return False
    return True


def _feedback(record: TraceRecord) -> bool:
    message = record.data.get("message")
    return (
        record.name == "session_message_committed"
        and isinstance(message, dict)
        and message.get("role") == "user"
        and message.get("name") == "extension_feedback"
        and bool(message.get("content"))
    )


def visible_checks(trace: TraceRun) -> tuple[dict[str, JsonValue], TraceRecord | None]:
    """Count observed check sequences without inferring what the model understood."""
    attempts = failures = feedback = rechecks = passed_after_edit = 0
    pending: TraceRecord | None = None
    last: TraceRecord | None = None
    received = edited = False
    verdict: JsonValue = None
    for record in trace.records:
        if record.name == "runtime_verification_completed":
            last = record
            attempts += 1
            value = record.data.get("runtime_verification")
            verdict = value if value in _VERDICTS else None
            if pending is not None and verdict is not None and _same_check(pending, record):
                rechecks += 1
                if received and edited and verdict == "passed":
                    passed_after_edit += 1
            pending = record if verdict == "failed" else None
            failures += int(pending is not None)
            received = edited = False
        elif pending is not None and pending.run_id == record.run_id:
            if not received and record.step_id == pending.step_id and _feedback(record):
                feedback += 1
                received = True
            elif (
                received
                and record.step_id > pending.step_id
                and record.name == "tool_call_completed"
                and isinstance(tool := record.data.get("tool"), str)
                and tool in EDIT_TOOLS
                and record.data.get("status") == "succeeded"
            ):
                edited = True
    return {
        "attempts": attempts,
        "failed_checks": failures,
        "feedback_messages": feedback,
        "rechecks": rechecks,
        "passes_after_edit": passed_after_edit,
        "last_verdict": verdict,
        "last_step_id": last.step_id if last else None,
    }, last
