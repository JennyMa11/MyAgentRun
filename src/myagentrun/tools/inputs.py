"""Common validation policy for built-in tools."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class StrictInput(BaseModel):
    """Reject unknown model-provided arguments."""

    model_config = ConfigDict(extra="forbid", frozen=True)
