"""Deterministic model-context views for reproducible experiments."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol, cast

from myagentrun.context.handoff import SummaryHandoff
from myagentrun.context.preview import _tool_result_preview
from myagentrun.context.progress import workspace_progress
from myagentrun.context.retrieval import RetrievedChunk
from myagentrun.context.rounds import RoundSelection, history_rounds
from myagentrun.context.snapshots import SnapshotRetriever
from myagentrun.domain import ContextView, JsonValue, Message, Role, estimate_tokens
from myagentrun.domain.harness import PreparedContext
from myagentrun.ports.protocols import ContextManager

_MIN_SUMMARY_CHARS = 100
_PINNED_PREFIX_LENGTH = 2
_FEEDBACK = frozenset({"model_feedback", "recovery_hint"})


_STATE = frozenset(
    {
        "plan_state",
        "modified_files",
        "open_error",
        "workspace_instructions",
        "repository_map",
        "verification_status",
        "system_prompt_updated",
    }
)


def _pinned_indices(history: tuple[Message, ...]) -> set[int]:
    """Retain the initial and current task independently of repair instructions."""
    pinned: set[int] = set()
    latest: dict[str, int] = {}
    for index, message in enumerate(history):
        if message.is_task:
            latest.setdefault("initial_task", index)
            latest["current_task"] = index
            latest.pop("extension_feedback", None)
        elif message.role is Role.USER and message.name == "extension_feedback":
            latest["extension_feedback"] = index
        elif message.role is Role.SYSTEM:
            if message.name is None or message.name == "critical_decision":
                pinned.add(index)
            elif message.name in _STATE:
                latest[message.name] = index
            elif message.name in _FEEDBACK and index == len(history) - 1:
                pinned.add(index)
    pinned.update(latest.values())
    return pinned


def _window_start(history: tuple[Message, ...], start: int, floor: int) -> int:
    """Move ``start`` back so a window never begins inside a tool-call round.

    An OpenAI-compatible provider rejects a request whose ``tool`` message has no
    preceding assistant message declaring the matching ``tool_call_id``, so a
    strategy that keeps only the last N messages must not cut a round in half.
    The window therefore grows backwards to the assistant message that opened the
    round — never past ``floor``, which is the pinned prefix.

    This is invisible under a scripted model, which does not validate the request
    it is handed, and surfaces against a real provider as an opaque HTTP 400 that
    looks exactly like a model failure.
    """
    index = start
    while index > floor and history[index].role is Role.TOOL:
        index -= 1
    return index


class FullHistoryContext:
    """Retain every authoritative message."""

    name: str = "full_history"
    version: str = "1.0"

    def build(self, history: tuple[Message, ...], task: str) -> ContextView:
        del task
        return ContextView(history, self.name, self.version, estimate_tokens(history))


@dataclass(frozen=True, slots=True)
class BudgetContext:
    """Keep pinned facts and newest complete turns inside a measured input budget."""

    input_budget: int = 8_192
    count_tokens: Callable[[tuple[Message, ...]], int] = estimate_tokens
    name: str = "budget"
    version: str = "1.2"

    def __post_init__(self) -> None:
        if self.input_budget < 1:
            raise ValueError("input_budget must be positive")

    def with_counter(self, counter: Callable[[tuple[Message, ...]], int]) -> ContextManager:
        return replace(self, count_tokens=counter)

    @staticmethod
    def _fill(history: tuple[Message, ...], selection: RoundSelection) -> None:
        seen_tools = False
        for group in reversed(list(history_rounds(history))):
            first = history[group.start]
            if group.start in selection.selected:
                continue
            if first.role is Role.SYSTEM and (first.name in _STATE or first.name in _FEEDBACK):
                continue
            turn = {i: history[i] for i in group}
            if first.tool_calls and not seen_tools:
                selection.consider_latest_round(turn)
                seen_tools = True
            else:
                selection.admit(turn)

    def build(self, history: tuple[Message, ...], task: str) -> ContextView:
        del task
        if len(history) < _PINNED_PREFIX_LENGTH:
            raise ValueError("budget context requires system and task messages")
        pinned = {i: history[i] for i in _pinned_indices(history)}
        selection = RoundSelection(self.input_budget, self.count_tokens)
        if not selection.admit(pinned):
            raise ValueError("pinned context exceeds input budget")
        self._fill(history, selection)
        metadata: dict[str, JsonValue] = {}
        omitted = [i for i in range(len(history)) if i not in selection.selected]
        progress = workspace_progress(history, omitted, metadata)
        if progress is not None:
            # Reserve a small, derived fact sheet before admitting older turns. This
            # also counts any provider framing and guidance via the actual counter.
            candidate = RoundSelection(self.input_budget, self.count_tokens)
            if candidate.admit({**pinned, len(history): progress}):
                self._fill(history, candidate)
                selection = candidate
                omitted = [i for i in range(len(history)) if i not in selection.selected]
            else:
                metadata["workspace_progress_omission_reason"] = "input_budget"
        messages = tuple(selection.selected[i] for i in sorted(selection.selected))
        return ContextView(
            messages,
            self.name,
            self.version,
            self.count_tokens(messages),
            omitted_messages=len(omitted),
            metadata={
                **metadata,
                "input_budget": self.input_budget,
                "pruned_tool_result_indices": list(selection.pruned),
                "omitted_indices": list(omitted),
                "omitted_estimated_tokens": estimate_tokens(
                    tuple(history[index] for index in omitted)
                )
                if omitted
                else 0,
                "omission_reason": "budget_or_superseded_state" if omitted else "none",
            },
        )


@dataclass(frozen=True, slots=True)
class SlidingWindowContext:
    """Pin system/task messages and keep the most recent remaining messages."""

    window_size: int = 20
    name: str = "sliding_window"
    version: str = "1.1"

    def __post_init__(self) -> None:
        if self.window_size < 1:
            msg = "window_size must be positive"
            raise ValueError(msg)

    def build(self, history: tuple[Message, ...], task: str) -> ContextView:
        del task
        start = 0
        extended = 0
        if len(history) > self.window_size + _PINNED_PREFIX_LENGTH:
            start = _window_start(
                history, len(history) - self.window_size, floor=_PINNED_PREFIX_LENGTH
            )
            extended = len(history) - start - self.window_size
        pinned = _pinned_indices(history)
        omitted = [i for i in range(start) if i not in pinned]
        metadata: dict[str, JsonValue] = {}
        progress = workspace_progress(history, omitted, metadata)
        front = tuple(history[i] for i in sorted(pinned) if i < start)
        if progress is not None:
            front = (*front, progress)
        selected = (*front, *history[start:])
        omitted_messages = tuple(history[i] for i in omitted)
        return ContextView(
            selected,
            self.name,
            self.version,
            estimate_tokens(selected),
            omitted_messages=len(omitted_messages),
            metadata={
                **metadata,
                "window_size": self.window_size,
                # Recorded so the adjustment is observable rather than a silent
                # widening of the window.  Zero for the common case.
                "window_extended_for_tool_round": extended,
                "omitted_indices": list(omitted),
                "omission_reason": "sliding_window" if omitted else "none",
                "omitted_estimated_tokens": estimate_tokens(omitted_messages)
                if omitted_messages
                else 0,
            },
        )


def _prune_answered_tool_results(
    history: tuple[Message, ...], pinned: set[int], last_assistant: int
) -> tuple[tuple[Message, ...], dict[int, bool]]:
    pruned: dict[int, bool] = {}
    messages = list(history)
    for index in range(last_assistant):
        if index in pinned:
            continue
        original = history[index]
        preview, failed = _tool_result_preview(original)
        if preview is not original:
            messages[index] = preview
            pruned[index] = failed
    return tuple(messages), pruned


@dataclass(frozen=True, slots=True)
class SummaryCompactionContext:
    """Compact older messages into a bounded, deterministic summary."""

    recent_messages: int = 12
    summary_max_chars: int = 4_000
    name: str = "summary_compaction"
    version: str = "1.1"
    prune_tool_results: bool = False
    model_summary: bool = False

    def new_handoff(self) -> SummaryHandoff | None:
        return SummaryHandoff() if self.model_summary else None

    def __post_init__(self) -> None:
        if self.recent_messages < 1 or self.summary_max_chars < _MIN_SUMMARY_CHARS:
            msg = "recent_messages must be positive and summary_max_chars must be at least 100"
            raise ValueError(msg)

    def build(self, history: tuple[Message, ...], task: str) -> ContextView:
        del task
        original = history
        pinned_indices = _pinned_indices(history)
        pruned: dict[int, bool] = {}
        last_assistant = -1
        if self.prune_tool_results:
            last_assistant = next(
                (i for i in reversed(range(len(history))) if history[i].role is Role.ASSISTANT),
                -1,
            )
            history, pruned = _prune_answered_tool_results(history, pinned_indices, last_assistant)
        metadata: dict[str, JsonValue] = {}
        if self.prune_tool_results:
            metadata["pruned_tool_result_indices"] = cast("list[JsonValue]", list(pruned))
        if len(history) <= self.recent_messages + 2:
            return ContextView(
                history, self.name, self.version, estimate_tokens(history), metadata=metadata
            )

        start = _window_start(history, len(history) - self.recent_messages, floor=2)
        if (
            self.prune_tool_results
            and last_assistant >= _PINNED_PREFIX_LENGTH
            and any(message.role is Role.TOOL for message in history[last_assistant + 1 :])
        ):
            start = min(start, last_assistant)
        omitted_indices = [index for index in range(start) if index not in pinned_indices]
        metadata["omitted_indices"] = list(omitted_indices)
        metadata["omission_reason"] = "summary_compaction" if omitted_indices else "none"
        if self.model_summary:
            metadata["model_summary_source_indices"] = cast(
                "list[JsonValue]", omitted_indices.copy()
            )
            reasoning_chars = sum(len(message.reasoning_content or "") for message in history)
            metadata["model_summary_pressure_estimate"] = (
                estimate_tokens(history) + (reasoning_chars + 3) // 4
            )
        # Recent known failures get space before routine old output fills the summary.
        if pruned:
            omitted_indices.sort(key=lambda index: (0, -index) if pruned.get(index) else (1, index))
        omitted = tuple(history[index] for index in omitted_indices)
        fragments: list[str] = []
        remaining = self.summary_max_chars
        for message in omitted:
            normalized = " ".join(message.content.split())
            fragment = f"[{message.role.value}] {normalized}\n"
            if len(fragment) > remaining:
                fragment = fragment[:remaining]
            fragments.append(fragment)
            remaining -= len(fragment)
            if remaining <= 0:
                break
        summary = Message(
            Role.USER,
            "Compacted earlier trace (derived, not authoritative):\n" + "".join(fragments),
            name="context_summary",
        )
        # Nothing safely compactable means no summary message at all, rather than
        # an empty one the model has to spend a turn reading.
        prefix = tuple(history[index] for index in sorted(pinned_indices) if index < start)
        head = (*prefix, summary) if omitted else prefix
        progress = workspace_progress(original, omitted_indices, metadata)
        if progress is not None:
            head = (*head, progress)
        selected = (*head, *history[start:])
        return ContextView(
            selected,
            self.name,
            self.version,
            estimate_tokens(selected),
            omitted_messages=len(omitted),
            metadata={
                **metadata,
                "recent_messages": self.recent_messages,
                "summary_source_messages": len(omitted),
                "window_extended_for_tool_round": len(history) - start - self.recent_messages,
                "omitted_estimated_tokens": estimate_tokens(omitted) if omitted else 0,
                "summary_estimated_tokens": estimate_tokens((summary,)) if omitted else 0,
            },
        )


class Retriever(Protocol):
    """Retrieve task-relevant repository chunks."""

    def search(self, query: str, *, limit: int) -> tuple[RetrievedChunk, ...]:
        """Return ranked chunks."""


@dataclass(frozen=True, slots=True)
class RetrievalContext:
    """Augment any base strategy with repository or symbol retrieval."""

    base: FullHistoryContext | SlidingWindowContext | SummaryCompactionContext
    retriever: Retriever
    limit: int = 5
    name: str = "repo_retrieval"
    version: str = "1.1"

    async def prepare(  # noqa: PLR0913, PLR0917 - explicit preparation and accounting inputs
        self,
        history: tuple[Message, ...],
        task: str,
        run_id: str,
        step_id: int,
        max_calls: int,
        account: Callable[[int, float], None] | None = None,
    ) -> PreparedContext:
        if isinstance(self.retriever, SnapshotRetriever):
            calls, duration = await self.retriever.prepare(
                task, run_id, step_id, max_calls, account
            )
            return PreparedContext(self.build(history, task), calls, duration)
        return PreparedContext(self.build(history, task))

    def build(self, history: tuple[Message, ...], task: str) -> ContextView:
        base_view = self.base.build(history, task)
        chunks = self.retriever.search(task, limit=self.limit)
        if not chunks:
            return ContextView(
                base_view.messages,
                f"{self.name}+{base_view.strategy}",
                self.version,
                base_view.estimated_tokens,
                base_view.omitted_messages,
                {**base_view.metadata, "retrieved_chunks": 0},
            )
        rendered = "\n\n".join(
            f"--- {chunk.path} (score={chunk.score:.2f}) ---\n{chunk.content}" for chunk in chunks
        )
        retrieval_message = Message(
            Role.USER,
            "Task-relevant repository context (read-only derived view):\n" + rendered,
            name="repo_retrieval",
        )
        messages = (*base_view.messages, retrieval_message)
        return ContextView(
            messages,
            f"{self.name}+{base_view.strategy}",
            self.version,
            estimate_tokens(messages),
            base_view.omitted_messages,
            {
                **base_view.metadata,
                "retrieved_chunks": len(chunks),
                "retrieved_paths": [chunk.path for chunk in chunks],
            },
        )
