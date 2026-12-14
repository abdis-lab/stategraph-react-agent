from __future__ import annotations

import itertools
import uuid

import pytest
from langchain_core.messages import AIMessage

from src import tools

_ids = itertools.count(1)


def call(name: str, **args) -> dict:
    return {"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}


def ai_tools(*calls: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


def ai_text(text: str) -> AIMessage:
    return AIMessage(content=text)


class ScriptedLLM:
    """Replays a script. Each item is an AIMessage or a function(messages) -> AIMessage."""

    def __init__(self, script):
        self.script = list(script)
        self.seen: list[list] = []

    def invoke(self, messages):
        self.seen.append(list(messages))
        item = self.script.pop(0) if self.script else ai_text("(script ended)")
        msg = item(messages) if callable(item) else item
        # Give each replayed tool call a fresh id, like a real model would.
        if msg.tool_calls:
            msg = AIMessage(content=msg.content, tool_calls=[{**c, "id": f"call_{next(_ids)}"} for c in msg.tool_calls])
        return msg


@pytest.fixture
def thread():
    return {"configurable": {"thread_id": f"test-{uuid.uuid4()}"}}


@pytest.fixture(autouse=True)
def clear_execution_log():
    tools.EXECUTION_LOG.clear()
    yield
    tools.EXECUTION_LOG.clear()
