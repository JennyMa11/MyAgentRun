"""Optional per-run model summaries. Only the loop executes the request."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from myagentrun.domain import ContextView, Message, ModelRequest, ModelResponse


@dataclass(frozen=True, slots=True)
class HandoffRequest:
    request: ModelRequest
    indices: tuple[int, ...]
    allowed_sources: frozenset[int]
    source_cursor: int


class Handoff(Protocol):
    @property
    def source_cursor(self) -> int: ...

    def plan(
        self,
        view: ContextView,
        history: tuple[Message, ...],
        step: int,
        input_allowance: int,
        count: Callable[[ModelRequest], int],
    ) -> HandoffRequest | None: ...
    def accept(self, response: ModelResponse, plan: HandoffRequest) -> bool: ...
    def apply(
        self, view: ContextView, count: Callable[[ModelRequest], int], limit: int
    ) -> ContextView: ...


@runtime_checkable
class HandoffProvider(Protocol):
    def new_handoff(self) -> Handoff | None:
        """Return fresh state for this run, or disable auxiliary model calls."""
