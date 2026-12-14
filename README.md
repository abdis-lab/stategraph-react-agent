# StateGraph ReAct Agent

[![tests](https://github.com/abdis-lab/stategraph-react-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/abdis-lab/stategraph-react-agent/actions/workflows/tests.yml)

AD331 Week 6 hands-on assignment. A ReAct agent built as an explicit **LangGraph StateGraph**
with thread-based memory (`MemorySaver`), a **circuit breaker** (6-step bound plus SHA-256
repeat detection), and a **human-in-the-loop gate** that pauses before sensitive tools.

## Graph

```mermaid
flowchart LR
    START --> agent[agent_node]
    agent -- no tool calls --> END
    agent -- tool calls --> cb[circuit_breaker]
    cb -- tripped --> err[error_node] --> END
    cb -- safe tools --> exec[tool_executor]
    cb -- sensitive tool --> gate[human_approval_gate<br/>interrupt]
    gate -- APPROVED --> exec
    gate -- REJECTED + ToolMessage --> agent
    exec --> agent
```

| Tool | Type |
|---|---|
| `query_service_metrics(service_name)` | safe |
| `check_billing_balance(account_id)` | safe |
| `scale_kubernetes_cluster(service_name, replica_count)` | **sensitive** (`metadata={"is_sensitive": True}`) |
| `execute_wire_transfer(recipient_id, amount_usd)` | **sensitive** |

The tools use simulated data and never touch real systems.

```
src/state.py            # AgentState TypedDict (messages with add_messages, counters, approval fields)
src/tools.py            # 2 safe + 2 sensitive tools
src/circuit_breaker.py  # normalized SHA-256 fingerprint + checks
src/graph.py            # nodes, conditional edges, interrupt(), MemorySaver
src/app.py              # Streamlit chat, thread id, state panel, approve/reject card
tests/                  # 13 tests: traversal, memory, cycle limits, hashing, HITL approve/reject
```

## Circuit breaker policies

- At most **6** agent iterations per user turn. On the 6th, a request for more tools trips the breaker.
- Each tool call is fingerprinted with SHA-256 over `json.dumps({"name", "args"}, sort_keys=True)`.
  If a call has the same fingerprint as the one right before it, the breaker trips.
- A rejected sensitive call is fingerprinted too, so if the model asks for the exact same thing
  again, the run ends with a clear message instead of asking for approval forever.
- When the breaker trips, every pending tool call gets a "not executed" ToolMessage and the agent ends with an explanation.

## Setup and run

```bash
uv sync                    # or: pip install -r requirements.txt
cp .env.example .env       # add OPENAI_API_KEY
streamlit run src/app.py
pytest -v                  # uses a scripted model, no API key needed
```

## AI use and audit

The code was written with Claude (AI). See [`ai_prompt_log.md`](ai_prompt_log.md).

## Status

- 13 tests pass with a scripted model, locally and in GitHub Actions.
- Not yet run against the live OpenAI API, and no video walkthrough is included.
