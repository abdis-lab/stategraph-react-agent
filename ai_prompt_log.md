# AI Prompt and Audit Log

- **Assistant used:** Claude (Anthropic), in an agentic coding session
- **What it wrote:** all of `src/` and `tests/`, plus the README
- **Honest note:** the code was generated in one session and checked against the brief's audit
  list while it was written. No separate first draft was saved, so this log has no
  before-and-after diff of an earlier AI draft. All 13 tests passed on the first run.

## 1. Prompt

The assignment's sample prompt, used as given: an `AgentState` TypedDict with `messages`,
`iteration_count`, `executed_tool_hashes`, `pending_approval` and `approval_status`; two safe and
two sensitive tools tagged `is_sensitive`; nodes `agent_node`, `circuit_breaker_node`,
`human_approval_gate`, `tool_executor_node` and `error_node` with the conditional edges from the
brief; `MemorySaver` with `interrupt()` and `thread_id` support.

## 2. Check against the brief's audit points

| Audit point | What the code does | Test |
|---|---|---|
| In-place state mutation | Every node returns a partial update dict. No node appends to `state["messages"]` | `test_nodes_return_updates_not_mutations` |
| Infinite loop on human rejection | The rejection ToolMessage says the user denied it and not to retry; the rejected call's hash is stored, so an identical retry trips the breaker | `test_rejection_informs_the_agent_and_skips_the_tool`, `test_rejected_call_retried_identically_does_not_loop` |
| Hashing `str(kwargs)` | `json.dumps(..., sort_keys=True, separators=(",", ":"))` before SHA-256 | `test_hash_ignores_key_order_and_whitespace` |
| Hard-coded global thread_id | The UI makes a new random thread id per browser session, and the tests use a new one per test | `test_memory_persists_per_thread_and_is_isolated` |

## 3. Other choices in the code

- When the breaker trips or a call is rejected, every tool call in the AI message gets a
  ToolMessage. Otherwise the next request to OpenAI on that thread would fail, because each
  `tool_call_id` needs an answer.
- `new_turn()` resets the per-turn counters (iteration count, hashes, approval fields) but keeps the
  thread's message history, so memory works and the 6-step limit applies to each request.

## 4. What was not verified

- No run against the live OpenAI API yet. The tests use a scripted model.
