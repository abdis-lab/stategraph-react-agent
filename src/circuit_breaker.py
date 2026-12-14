"""Tool-call fingerprinting and loop detection."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

from .state import MAX_ITERATIONS


def tool_call_hash(name: str, args: dict[str, Any]) -> str:
    """SHA-256 of the tool name and its arguments, with keys sorted and whitespace removed,
    so the same call always gets the same hash no matter how the dict was built."""
    payload = json.dumps({"name": name, "args": args or {}}, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check(iteration_count: int, previous_hashes: list[str], tool_calls: list[dict]) -> Optional[str]:
    """Return a reason string if the breaker should trip, else None."""
    if iteration_count >= MAX_ITERATIONS:
        return f"reached the limit of {MAX_ITERATIONS} reasoning steps"
    last = previous_hashes[-1] if previous_hashes else None
    for call in tool_calls:
        h = tool_call_hash(call["name"], call.get("args", {}))
        if h == last:
            return f"the same {call['name']} call was repeated with identical arguments"
        last = h
    return None
