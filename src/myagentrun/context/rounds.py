"""Admission of complete assistant/tool rounds under a measured input budget."""

from bisect import bisect_left
from collections.abc import Callable, Iterator

from myagentrun.context.preview import _tool_result_preview
from myagentrun.domain import Message, Role, estimate_tokens
from myagentrun.domain.models import estimated_characters, tokens_from_characters


def history_rounds(history: tuple[Message, ...]) -> Iterator[range]:
    """Check protocol integrity before selection can mask a malformed turn."""
    start = 0
    while start < len(history):
        message = history[start]
        end = start + 1
        if message.role is Role.TOOL:
            raise ValueError("history contains an orphan reply outside a tool round")
        if message.tool_calls:
            pending = {call.call_id for call in message.tool_calls}
            if len(pending) != len(message.tool_calls) or message.role is not Role.ASSISTANT:
                raise ValueError("history contains an invalid tool round")
            while end < len(history) and history[end].role is Role.TOOL:
                reply = history[end].tool_call_id
                if reply is None or reply not in pending:
                    raise ValueError("history contains an unmatched reply in a tool round")
                pending.remove(reply)
                end += 1
            if pending:
                raise ValueError("history contains an incomplete tool round")
        yield range(start, end)
        start = end


class RoundSelection:
    """Keep original positions even when substituting a derived tool observation."""

    def __init__(self, budget: int, counter: Callable[[tuple[Message, ...]], int]) -> None:
        self._budget = budget
        self._counter = counter
        self._characters = 0
        self._positions: list[int] = []
        self._ordered: tuple[Message, ...] = ()
        self.selected: dict[int, Message] = {}
        self.pruned: list[int] = []

    def admit(self, group: dict[int, Message]) -> bool:
        """Default estimation rounds once per request. Custom counters need full messages."""
        if self._counter is estimate_tokens:
            total = self._characters + estimated_characters(group.values())
            if tokens_from_characters(total) > self._budget:
                return False
            self._characters = total
        else:
            # Pinned positions enter first. Each subsequent complete turn occupies
            # one contiguous gap, even if pinned facts are interleaved in history.
            indices = sorted(group)
            offset = bisect_left(self._positions, indices[0]) if indices else 0
            addition = tuple(group[i] for i in indices)
            candidate = self._ordered[:offset] + addition + self._ordered[offset:]
            if self._counter(candidate) > self._budget:
                return False
            self._ordered = candidate
            self._positions[offset:offset] = indices
        self.selected.update(group)
        return True

    def consider_latest_round(self, group: dict[int, Message]) -> None:
        """Try the original round first, then a bounded projection with the same IDs."""
        if self.admit(group):
            return
        compact = {i: _tool_result_preview(m, under_pressure=True)[0] for i, m in group.items()}
        changed = [i for i, m in group.items() if m is not compact[i]]
        if changed and self.admit(compact):
            self.pruned.extend(changed)
