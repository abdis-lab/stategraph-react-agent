"""Typed graph state. Nodes never mutate it in place; they return partial updates."""

from __future__ import annotations

from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

MAX_ITERATIONS = 6  # hard bound on agent reasoning cycles per user turn


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    iteration_count: int
    executed_tool_hashes: list[str]
    pending_approval: Optional[dict]
    approval_status: Optional[Literal["APPROVED", "REJECTED"]]
    halt_reason: Optional[str]
