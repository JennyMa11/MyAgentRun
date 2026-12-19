"""Bounded extraction of diagnostic lines from structured tool output."""

import re
from collections import deque

from myagentrun.domain.models import JsonValue

_ERROR = re.compile(r"(error|failed|failure|traceback|exception|assertion|not found)", re.I)
_LINE_CHARS = 300


def _excerpt(line: str) -> str:
    return line if len(line) <= _LINE_CHARS else line[:140] + " ... " + line[-155:]


def diagnostics(result: JsonValue, *, limit: int = 10) -> list[str]:
    """Give the last and first matching lines of each stream priority over noise."""
    if not isinstance(result, dict) or limit <= 0:
        return []
    recent: deque[str] = deque(maxlen=limit)
    first: list[str] = []
    last: list[str] = []
    tails: list[str] = []
    for key in ("stderr", "stdout"):
        value = result.get(key)
        if not isinstance(value, str):
            continue
        head = tail = final = ""
        for line in value.splitlines():
            normalized = line.strip()
            if not normalized:
                continue
            final = normalized
            if _ERROR.search(normalized):
                tail = _excerpt(normalized)
                head = head or tail
                recent.append(tail)
        if head:
            first.append(head)
            last.append(tail)
        if final:
            tails.append(_excerpt(final))
    ranked = list(dict.fromkeys((*last, *first, *reversed(recent))))
    if not ranked and result.get("exit_code") not in (0, None):
        ranked = tails
    return ranked[:limit]
