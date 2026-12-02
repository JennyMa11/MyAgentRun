"""Parse operator requests to adjust the next turn budget."""

import math
from dataclasses import replace

from myagentrun.domain import AgentBudget
from myagentrun.turn_display import _write


def parse_budget(budget: AgentBudget, key: str, raw: str) -> AgentBudget | None:  # noqa: PLR0911
    if key == "seconds":
        try:
            seconds = float(raw)
        except ValueError:
            _write(f"Invalid value for seconds: {raw}")
            return None
        if not math.isfinite(seconds) or seconds <= 0:
            _write("Budget values must be positive.")
            return None
        return replace(budget, max_duration_seconds=seconds)
    if key not in {"steps", "tokens", "tools", "tool-calls"}:
        _write("Unknown budget key. Use steps, tokens, tools or seconds.")
        return None
    try:
        value = int(raw)
    except ValueError:
        _write(f"Invalid value for {key}: {raw}")
        return None
    if value <= 0:
        _write("Budget values must be positive.")
        return None
    if key == "steps":
        return replace(budget, max_steps=value)
    if key == "tokens":
        return replace(budget, max_tokens=value)
    return replace(budget, max_tool_calls=value)
