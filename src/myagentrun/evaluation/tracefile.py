"""Typed, read-only view over a JSONL runtime trace.

The trace file is the fact source. Everything else in this package — latency,
failure diagnosis, replay, diff — is a *view* computed from these records and can be
regenerated at any time without re-running a model.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from myagentrun.domain import REDACTED, JsonValue


class TraceError(RuntimeError):
    """Unreadable or malformed trace file."""


@dataclass(frozen=True, slots=True)
class TraceRecord:
    """One durable runtime fact."""

    name: str
    run_id: str
    step_id: int
    data: dict[str, JsonValue] = field(default_factory=dict)
    occurred_at: str = ""
    schema_version: str = "1.0"


def tool_argument_keys(records: Iterable[TraceRecord]) -> dict[tuple[int, str], str]:
    """Index comparable arguments locally. Execution events override model proposals."""
    arguments: dict[tuple[int, str], JsonValue] = {}
    for record in records:
        if record.name == "tool_call_started":
            call_id = record.data.get("call_id")
            if isinstance(call_id, str) and call_id:
                arguments[record.step_id, call_id] = record.data.get("arguments")
        elif record.name == "model_call_completed":
            proposed = record.data.get("tool_calls")
            if isinstance(proposed, list):
                for proposal in proposed:
                    if isinstance(proposal, dict):
                        call_id = proposal.get("call_id")
                        if isinstance(call_id, str) and call_id:
                            arguments.setdefault(
                                (record.step_id, call_id), proposal.get("arguments")
                            )
    comparable = {}
    for key, value in arguments.items():
        if value is None:
            continue
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
        if REDACTED not in encoded:
            comparable[key] = encoded
    return comparable


def _count(value: JsonValue) -> int | None:
    return value if type(value) is int and value >= 0 else None


@dataclass(frozen=True, slots=True)
class _Receipt:
    input_tokens: int
    output_tokens: int
    cached: int | None
    complete: bool

    @classmethod
    def from_record(cls, call: TraceRecord) -> _Receipt:
        inbound = _count(call.data.get("input_tokens"))
        outbound = _count(call.data.get("output_tokens"))
        cached = _count(call.data.get("cached_input_tokens"))
        return cls(
            inbound or 0,
            outbound or 0,
            cached if cached is not None and inbound is not None and cached <= inbound else None,
            inbound is not None
            and outbound is not None
            and call.data.get("usage_known", True) is True,
        )


@dataclass(frozen=True, slots=True)
class TraceUsage:
    """Observed logical calls, including partial provider receipts and unpaired starts."""

    receipts: tuple[_Receipt, ...]
    model_calls: int
    unknown_usage_calls: int
    token_usage_complete: bool


def _token_totals(records: Iterable[TraceRecord]) -> tuple[int, int, int]:
    input_tokens = output_tokens = cached = 0
    for record in records:
        if record.name in {"model_call_completed", "model_call_failed"}:
            receipt = _Receipt.from_record(record)
            input_tokens += receipt.input_tokens
            output_tokens += receipt.output_tokens
            cached += receipt.cached or 0
    return input_tokens, output_tokens, cached


@dataclass(frozen=True, slots=True)
class TraceStep:
    """All facts belonging to one agent step, in execution order."""

    step_id: int
    context: TraceRecord | None = None
    model_call: TraceRecord | None = None
    tool_calls: tuple[TraceRecord, ...] = ()
    permissions: tuple[TraceRecord, ...] = ()
    model_calls: tuple[TraceRecord, ...] = ()
    argument_keys: tuple[str | None, ...] = field(default=(), repr=False)

    @property
    def tokens(self) -> tuple[int, int, int]:
        """Count primary, failed and auxiliary model calls while keeping the decision separate."""
        return _token_totals(self.model_calls)

    @property
    def total_tokens(self) -> int:
        """Count input and output once, including the cached input subset."""
        tokens_in, tokens_out, _ = self.tokens
        return tokens_in + tokens_out

    @property
    def tool_names(self) -> tuple[str, ...]:
        """Return the tools invoked in this step, in call order."""
        return tuple(str(record.data.get("tool", "")) for record in self.tool_calls)


@dataclass(frozen=True, slots=True)
class TraceRun:
    """A complete trace file with indexed accessors."""

    path: Path
    records: tuple[TraceRecord, ...]

    @classmethod
    def from_file(cls, path: Path, *, run_id: str | None = None) -> TraceRun:
        """Validate the trace and select its primary run or an explicit child run."""
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            msg = f"cannot read trace file: {path}"
            raise TraceError(msg) from exc
        records: list[TraceRecord] = []
        for number, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = _RecordInput.model_validate_json(stripped)
            except ValidationError as exc:
                msg = f"invalid trace record at {path}:{number}"
                raise TraceError(msg) from exc
            records.append(
                TraceRecord(
                    name=parsed.name,
                    run_id=parsed.run_id,
                    step_id=parsed.step_id,
                    data=parsed.data,
                    occurred_at=parsed.occurred_at,
                    schema_version=parsed.schema_version,
                )
            )
        trace = cls(path, tuple(records))
        if not records:
            return trace
        selected = run_id or next(
            (
                record.run_id
                for record in records
                if record.name == "run_started" and "parent_run_id" not in record.data
            ),
            records[0].run_id,
        )
        return trace.for_run(selected)

    def for_run(self, run_id: str) -> TraceRun:
        """Derive a run-specific view without mixing steps or terminal states."""
        selected = tuple(record for record in self.records if record.run_id == run_id)
        if not selected:
            raise TraceError(f"run not found in trace: {run_id}")
        return type(self)(self.path, selected)

    @classmethod
    def from_records(
        cls, records: tuple[TraceRecord, ...], *, path: Path | None = None
    ) -> TraceRun:
        """Build a trace view from in-memory records, for tests and embedding."""
        return cls(path or Path("<memory>"), records)

    def by_name(self, name: str) -> tuple[TraceRecord, ...]:
        """Return every record with the given event name."""
        return tuple(record for record in self.records if record.name == name)

    def named(self, name: str) -> TraceRecord | None:
        """Return the first record with the given event name."""
        for record in self.records:
            if record.name == name:
                return record
        return None

    def final(self) -> TraceRecord | None:
        """Return the terminal ``run_finished`` record, if the run completed."""
        return self.named("run_finished")

    def status(self) -> str:
        """Return the terminal status, or ``unknown`` when the trace is truncated."""
        final = self.final()
        if final is None:
            return "unknown"
        return str(final.data.get("status", "unknown"))

    def failure_reason(self) -> str | None:
        """Return the terminal failure reason recorded by the loop."""
        final = self.final()
        if final is None:
            return None
        reason = final.data.get("failure_reason")
        return reason if isinstance(reason, str) and reason else None

    def loop_view(self) -> TraceRun:
        """Exclude post-run reporting without removing records from the underlying trace."""
        for index, record in enumerate(self.records):
            if record.name == "run_finished":
                if index + 1 < len(self.records):
                    return type(self)(self.path, self.records[: index + 1])
                break
        return self

    def steps(self) -> tuple[TraceStep, ...]:
        """Order steps by ID and retain event order even for repeated identical records."""
        grouped: dict[int, list[TraceRecord]] = {}
        for record in self.records:
            if record.step_id > 0:
                grouped.setdefault(record.step_id, []).append(record)
        return tuple(self._build_step(step_id, items) for step_id, items in sorted(grouped.items()))

    @staticmethod
    def _build_step(step_id: int, items: list[TraceRecord]) -> TraceStep:
        context: TraceRecord | None = None
        model_call: TraceRecord | None = None
        model_calls: list[TraceRecord] = []
        tool_calls: list[TraceRecord] = []
        permissions: list[TraceRecord] = []
        for record in items:
            if record.name == "context_built":
                context = record
            elif record.name in {"model_call_completed", "model_call_failed"}:
                model_calls.append(record)
                if record.data.get("purpose") != "context_summary":
                    model_call = record
            elif record.name == "tool_call_completed":
                tool_calls.append(record)
            elif record.name == "permission_decided":
                permissions.append(record)
        arguments = tool_argument_keys(items)
        return TraceStep(
            step_id,
            context,
            model_call,
            tuple(tool_calls),
            tuple(permissions),
            tuple(model_calls),
            tuple(
                arguments.get((step_id, as_str(call.data.get("call_id")))) for call in tool_calls
            ),
        )

    def usage(self) -> TraceUsage:
        """Match starts only to later receipts for the same step and model purpose."""
        pending: Counter[tuple[str, int, str]] = Counter()
        receipts: list[_Receipt] = []
        final = None
        for record in self.records:
            if record.name == "run_finished":
                final = record
                break
            if record.name not in {
                "model_call_started",
                "model_call_completed",
                "model_call_failed",
            }:
                continue
            key = record.run_id, record.step_id, as_str(record.data.get("purpose"))
            if record.name == "model_call_started":
                pending[key] += 1
                continue
            if pending[key]:
                pending[key] -= 1
            receipts.append(_Receipt.from_record(record))
        unmatched = pending.total()
        unknown = unmatched + sum(not item.complete for item in receipts)
        if final is not None:
            unknown = max(unknown, _count(final.data.get("unknown_usage_calls")) or 0)
        return TraceUsage(
            tuple(receipts), len(receipts) + unmatched, unknown, unknown == 0 and final is not None
        )

    def total_tokens(self) -> tuple[int, int, int]:
        """Return summed input, output, and cached-input tokens over model calls."""
        final = self.final()
        if final is not None and "team_steps" in final.data:
            return (
                _as_int(final.data.get("input_tokens")),
                _as_int(final.data.get("output_tokens")),
                _as_int(final.data.get("cached_input_tokens")),
            )
        return _token_totals(self.records)

    def cost_usd(self) -> float:
        """Return the summed model spend recorded in the trace."""
        final = self.final()
        if final is not None and "team_steps" in final.data:
            return _as_float(final.data.get("cost_usd"))
        return sum(
            _as_float(record.data.get("cost_usd"))
            for record in self.records
            if record.name in {"model_call_completed", "model_call_failed"}
        )

    def tool_call_count(self) -> int:
        """Return the number of completed tool calls."""
        final = self.final()
        if final is not None and "team_steps" in final.data:
            return _as_int(final.data.get("tool_calls"))
        return len(self.by_name("tool_call_completed"))

    def tool_names(self) -> tuple[str, ...]:
        """Return every completed tool name in call order."""
        return tuple(
            str(record.data.get("tool", "")) for record in self.by_name("tool_call_completed")
        )


class _RecordInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: str = "1.0"
    name: str = Field(min_length=1)
    run_id: str = ""
    step_id: int = 0
    occurred_at: str = ""
    data: dict[str, JsonValue] = Field(default_factory=dict)


def as_int(value: JsonValue, default: int = 0) -> int:
    """Coerce a JSON value to an int without accepting booleans."""
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return default


def as_float(value: JsonValue, default: float = 0.0) -> float:
    """Coerce a JSON value to a float without accepting booleans."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    return default


def as_str(value: JsonValue, default: str = "") -> str:
    """Coerce a JSON value to a string."""
    return value if isinstance(value, str) else default


_as_int = as_int
_as_float = as_float
_as_str = as_str


__all__ = [
    "TraceError",
    "TraceRecord",
    "TraceRun",
    "TraceStep",
    "TraceUsage",
    "as_float",
    "as_int",
    "as_str",
]
