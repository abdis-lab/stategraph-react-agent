"""StateGraph ReAct agent with a circuit breaker and a human approval gate.

agent ──tool calls──► circuit_breaker ──safe──────────► tool_executor ──► agent
  │                      │  └─sensitive─► human_approval_gate ─APPROVED─┘
  │                      │                       └─REJECTED (ToolMessage)──► agent
  │                      └─tripped──► error_node ──► END
  └─no tool calls──► END
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import circuit_breaker
from .state import AgentState
from .tools import SENSITIVE_TOOLS, TOOLS_BY_NAME

SYSTEM_PROMPT = (
    "You are an SRE and billing operations assistant. Use the tools to check facts before acting. "
    "Scaling a cluster and sending a wire transfer need human approval. If a tool result starts "
    "with 'REJECTED BY HUMAN', the user said no: do not call that tool again for this request. "
    "Tell the user it was not done and suggest a safe next step instead."
)
REJECTION_PREFIX = "REJECTED BY HUMAN"
MAX_HASH_HISTORY = 20


def _last_ai(state: AgentState) -> AIMessage | None:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, AIMessage):
            return msg
    return None


def make_graph(llm: Any, checkpointer: Any = None):
    """llm: anything with .invoke(messages) -> AIMessage, e.g. ChatOpenAI(...).bind_tools(TOOLS)."""

    def agent_node(state: AgentState) -> dict:
        response = llm.invoke([SystemMessage(SYSTEM_PROMPT), *state.get("messages", [])])
        return {"messages": [response], "iteration_count": state.get("iteration_count", 0) + 1}

    def route_after_agent(state: AgentState) -> str:
        last = _last_ai(state)
        return "circuit_breaker" if last is not None and last.tool_calls else END

    def circuit_breaker_node(state: AgentState) -> dict:
        calls = _last_ai(state).tool_calls
        reason = circuit_breaker.check(
            state.get("iteration_count", 0), state.get("executed_tool_hashes", []), calls
        )
        if reason:
            return {"halt_reason": reason}
        sensitive = [c for c in calls if c["name"] in SENSITIVE_TOOLS]
        if sensitive:
            return {
                "halt_reason": None,
                "pending_approval": {"tool_calls": [{"id": c["id"], "name": c["name"], "args": c["args"]} for c in sensitive]},
            }
        return {"halt_reason": None, "pending_approval": None}

    def route_after_breaker(state: AgentState) -> str:
        if state.get("halt_reason"):
            return "error_node"
        if state.get("pending_approval"):
            return "human_approval_gate"
        return "tool_executor"

    def human_approval_gate(state: AgentState) -> dict:
        pending = state["pending_approval"]
        # Pauses the graph here; the state is saved by the checkpointer until someone resumes it.
        decision = interrupt({"type": "approval_request", **pending})
        approved = str(decision.get("decision") if isinstance(decision, dict) else decision).upper() == "APPROVED"
        if approved:
            return {"approval_status": "APPROVED", "pending_approval": None}
        # Answer every tool call in the AI message, so the conversation stays valid for the LLM,
        # and remember the rejected calls so an identical retry trips the circuit breaker.
        calls = _last_ai(state).tool_calls
        rejections = [
            ToolMessage(
                tool_call_id=c["id"],
                name=c["name"],
                content=(
                    f"{REJECTION_PREFIX}: the user denied authorization for {c['name']}({c['args']}). "
                    "Do not retry this action. Tell the user it was not done."
                    if c["name"] in SENSITIVE_TOOLS
                    else f"Skipped: {c['name']} was in the same batch as an action the user rejected."
                ),
            )
            for c in calls
        ]
        hashes = state.get("executed_tool_hashes", []) + [
            circuit_breaker.tool_call_hash(c["name"], c["args"]) for c in calls
        ]
        return {
            "approval_status": "REJECTED",
            "pending_approval": None,
            "messages": rejections,
            "executed_tool_hashes": hashes[-MAX_HASH_HISTORY:],
        }

    def route_after_gate(state: AgentState) -> str:
        return "tool_executor" if state.get("approval_status") == "APPROVED" else "agent_node"

    def tool_executor(state: AgentState) -> dict:
        calls = _last_ai(state).tool_calls
        results, hashes = [], list(state.get("executed_tool_hashes", []))
        for c in calls:
            tool = TOOLS_BY_NAME.get(c["name"])
            try:
                output = tool.invoke(c["args"]) if tool else f"Error: unknown tool '{c['name']}'."
            except Exception as e:  # bad args, validation errors
                output = f"Error running {c['name']}: {type(e).__name__}"
            results.append(ToolMessage(tool_call_id=c["id"], name=c["name"], content=str(output)))
            hashes.append(circuit_breaker.tool_call_hash(c["name"], c["args"]))
        return {"messages": results, "executed_tool_hashes": hashes[-MAX_HASH_HISTORY:], "approval_status": None}

    def error_node(state: AgentState) -> dict:
        calls = (_last_ai(state).tool_calls if _last_ai(state) else []) or []
        reason = state.get("halt_reason") or "an unknown problem"
        not_run = [
            ToolMessage(tool_call_id=c["id"], name=c["name"], content=f"Not executed: circuit breaker tripped ({reason}).")
            for c in calls
        ]
        final = AIMessage(content=f"I stopped because {reason}. Nothing else was executed. Please rephrase or narrow the request.")
        return {"messages": [*not_run, final], "pending_approval": None}

    builder = StateGraph(AgentState)
    builder.add_node("agent_node", agent_node)
    builder.add_node("circuit_breaker", circuit_breaker_node)
    builder.add_node("human_approval_gate", human_approval_gate)
    builder.add_node("tool_executor", tool_executor)
    builder.add_node("error_node", error_node)

    builder.add_edge(START, "agent_node")
    builder.add_conditional_edges("agent_node", route_after_agent, {"circuit_breaker": "circuit_breaker", END: END})
    builder.add_conditional_edges(
        "circuit_breaker",
        route_after_breaker,
        {"error_node": "error_node", "human_approval_gate": "human_approval_gate", "tool_executor": "tool_executor"},
    )
    builder.add_conditional_edges(
        "human_approval_gate", route_after_gate, {"tool_executor": "tool_executor", "agent_node": "agent_node"}
    )
    builder.add_edge("tool_executor", "agent_node")
    builder.add_edge("error_node", END)
    return builder.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver())


def new_turn(text: str) -> dict:
    """Input for a new user message: resets the per-turn counters but keeps the thread's memory."""
    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(text)],
        "iteration_count": 0,
        "halt_reason": None,
        "approval_status": None,
        "pending_approval": None,
        "executed_tool_hashes": [],
    }


def openai_llm(model: str = "gpt-4o-mini"):
    from langchain_openai import ChatOpenAI

    from .tools import TOOLS

    return ChatOpenAI(model=model, temperature=0).bind_tools(TOOLS)
