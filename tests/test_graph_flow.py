from langchain_core.messages import HumanMessage, ToolMessage

from src.graph import make_graph, new_turn
from tests.conftest import ScriptedLLM, ai_text, ai_tools, call


def test_safe_tool_round_trip(thread):
    llm = ScriptedLLM([ai_tools(call("query_service_metrics", service_name="checkout")), ai_text("Checkout CPU is 91%.")])
    graph = make_graph(llm)
    out = graph.invoke(new_turn("How is checkout doing?"), thread)
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1 and "'cpu_pct': 91" in tool_msgs[0].content
    assert out["messages"][-1].content == "Checkout CPU is 91%."
    assert out["iteration_count"] == 2 and len(out["executed_tool_hashes"]) == 1


def test_direct_answer_ends_without_tools(thread):
    graph = make_graph(ScriptedLLM([ai_text("Hello!")]))
    out = graph.invoke(new_turn("hi"), thread)
    assert out["messages"][-1].content == "Hello!" and out["iteration_count"] == 1
    assert graph.get_state(thread).next == ()


def test_memory_persists_per_thread_and_is_isolated(thread):
    llm = ScriptedLLM([ai_text("Noted, your account is ACME-001."), ai_text("It is ACME-001."), ai_text("I don't know.")])
    graph = make_graph(llm)
    graph.invoke(new_turn("My account is ACME-001."), thread)
    graph.invoke(new_turn("What is my account?"), thread)
    second_call = llm.seen[1]
    assert any(isinstance(m, HumanMessage) and "ACME-001" in m.content for m in second_call)
    other = {"configurable": {"thread_id": "a-different-session"}}
    graph.invoke(new_turn("What is my account?"), other)
    third_call = llm.seen[2]
    assert not any("ACME-001" in str(m.content) for m in third_call)


def test_nodes_return_updates_not_mutations(thread):
    """The checkpoint before a step must not change after the step runs."""
    llm = ScriptedLLM([ai_tools(call("check_billing_balance", account_id="ACME-001")), ai_text("Balance is $12,450.75.")])
    graph = make_graph(llm)
    graph.invoke(new_turn("balance?"), thread)
    history = list(graph.get_state_history(thread))
    counts = [len(s.values.get("messages", [])) for s in reversed(history)]
    assert counts == sorted(counts)  # message lists only grow from checkpoint to checkpoint
    assert len(history[-2].values["messages"]) == 1  # the first saved state still has just the user message
