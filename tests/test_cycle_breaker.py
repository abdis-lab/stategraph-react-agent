from src.circuit_breaker import check, tool_call_hash
from src.graph import make_graph, new_turn
from src.state import MAX_ITERATIONS
from tests.conftest import ScriptedLLM, ai_tools, call


def test_hash_ignores_key_order_and_whitespace():
    a = tool_call_hash("execute_wire_transfer", {"recipient_id": "R1", "amount_usd": 50.0})
    b = tool_call_hash("execute_wire_transfer", {"amount_usd": 50.0, "recipient_id": "R1"})
    c = tool_call_hash("execute_wire_transfer", {"amount_usd": 51.0, "recipient_id": "R1"})
    assert a == b != c and len(a) == 64


def test_check_trips_on_consecutive_repeat_and_iteration_limit():
    h = tool_call_hash("query_service_metrics", {"service_name": "search"})
    same = [{"name": "query_service_metrics", "args": {"service_name": "search"}}]
    assert check(1, [h], same) is not None
    assert check(1, [], same) is None
    assert "limit" in check(MAX_ITERATIONS, [], same)


def test_repeated_identical_failing_call_is_broken(thread):
    looping = ai_tools(call("query_service_metrics", service_name="nonexistent"))
    llm = ScriptedLLM([looping] * 10)
    out = make_graph(llm).invoke(new_turn("metrics for nonexistent"), thread)
    final = out["messages"][-1].content
    assert "repeated with identical arguments" in final
    assert len(llm.seen) == 2  # first call ran, the identical second call tripped the breaker


def test_iteration_bound_stops_within_six_cycles(thread):
    services = ["checkout", "search", "payments"] * 4
    llm = ScriptedLLM([ai_tools(call("query_service_metrics", service_name=s)) for s in services])
    out = make_graph(llm).invoke(new_turn("keep checking"), thread)
    assert out["iteration_count"] == MAX_ITERATIONS
    assert "limit of 6" in out["messages"][-1].content
    assert len(llm.seen) == MAX_ITERATIONS
