from langchain_core.messages import ToolMessage
from langgraph.types import Command

from src import tools
from src.graph import REJECTION_PREFIX, make_graph, new_turn
from tests.conftest import ScriptedLLM, ai_text, ai_tools, call


def _scale_then(reply):
    return ScriptedLLM([ai_tools(call("scale_kubernetes_cluster", service_name="checkout", replica_count=6)), reply])


def test_sensitive_call_pauses_before_execution(thread):
    graph = make_graph(_scale_then(ai_text("done")))
    out = graph.invoke(new_turn("Scale checkout to 6"), thread)
    state = graph.get_state(thread)
    assert state.next == ("human_approval_gate",)
    assert state.values["pending_approval"]["tool_calls"][0]["name"] == "scale_kubernetes_cluster"
    assert "__interrupt__" in out
    assert tools.EXECUTION_LOG == []  # nothing ran while waiting


def test_approval_resumes_and_executes(thread):
    graph = make_graph(_scale_then(ai_text("Checkout is now at 6 replicas.")))
    graph.invoke(new_turn("Scale checkout to 6"), thread)
    out = graph.invoke(Command(resume="APPROVED"), thread)
    assert tools.EXECUTION_LOG == [("scale_kubernetes_cluster", {"service_name": "checkout", "replica_count": 6})]
    assert out["messages"][-1].content == "Checkout is now at 6 replicas."
    assert graph.get_state(thread).next == ()


def test_rejection_informs_the_agent_and_skips_the_tool(thread):
    llm = _scale_then(ai_text("Okay, I did not scale checkout."))
    graph = make_graph(llm)
    graph.invoke(new_turn("Scale checkout to 6"), thread)
    out = graph.invoke(Command(resume={"decision": "REJECTED"}), thread)
    assert tools.EXECUTION_LOG == []
    rejection = [m for m in out["messages"] if isinstance(m, ToolMessage)][-1]
    assert rejection.content.startswith(REJECTION_PREFIX)
    # The model saw the rejection on its next turn
    assert any(isinstance(m, ToolMessage) and REJECTION_PREFIX in m.content for m in llm.seen[-1])
    assert out["messages"][-1].content == "Okay, I did not scale checkout."


def test_rejected_call_retried_identically_does_not_loop(thread):
    transfer = ai_tools(call("execute_wire_transfer", recipient_id="VENDOR-9", amount_usd=500.0))
    llm = ScriptedLLM([transfer, transfer, transfer])
    graph = make_graph(llm)
    graph.invoke(new_turn("Pay VENDOR-9 $500"), thread)
    out = graph.invoke(Command(resume="REJECTED"), thread)
    assert graph.get_state(thread).next == ()  # no second approval prompt
    assert "repeated with identical arguments" in out["messages"][-1].content
    assert tools.EXECUTION_LOG == []


def test_safe_tools_never_interrupt(thread):
    llm = ScriptedLLM([ai_tools(call("check_billing_balance", account_id="GLOBEX-042")), ai_text("$310.20")])
    graph = make_graph(llm)
    out = graph.invoke(new_turn("balance for GLOBEX-042"), thread)
    assert "__interrupt__" not in out and out["messages"][-1].content == "$310.20"
