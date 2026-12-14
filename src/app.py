"""Streamlit UI: chat, per-session thread_id, live graph state, and approve/reject cards.

Run:  streamlit run src/app.py   (needs OPENAI_API_KEY in .env)
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.graph import make_graph, new_turn, openai_llm  # noqa: E402

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

st.set_page_config(page_title="StateGraph ReAct Agent", page_icon="🧭", layout="wide")
st.title("🧭 StateGraph ReAct Agent")
st.caption("LangGraph agent with thread memory, a 6-step circuit breaker and human approval for risky tools.")

if not os.environ.get("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    st.stop()


@st.cache_resource
def get_graph(model: str):
    return make_graph(openai_llm(model))  # one MemorySaver per server process


with st.sidebar:
    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"])
    st.session_state.setdefault("thread_id", f"session-{uuid.uuid4().hex[:8]}")  # unique per browser session
    st.text_input("Thread id", key="thread_id")
    if st.button("New session"):
        st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
        st.rerun()

graph = get_graph(model)
config = {"configurable": {"thread_id": st.session_state.thread_id}}
state = graph.get_state(config)
values = state.values or {}

with st.sidebar:
    st.subheader("Graph state")
    st.metric("Iteration count", values.get("iteration_count", 0))
    st.write("Next node:", state.next[0] if state.next else "END")
    st.write("Tool hashes:", [h[:10] for h in values.get("executed_tool_hashes", [])])
    if values.get("halt_reason"):
        st.warning(f"Breaker: {values['halt_reason']}")

for msg in values.get("messages", []):
    if isinstance(msg, HumanMessage):
        st.chat_message("user").markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            if msg.content:
                st.markdown(msg.content)
            for c in msg.tool_calls:
                st.caption(f"🔧 wants to call `{c['name']}` with {c['args']}")
    elif isinstance(msg, ToolMessage):
        st.chat_message("assistant", avatar="🛠️").code(f"{msg.name}: {msg.content}")

pending = values.get("pending_approval") if state.next == ("human_approval_gate",) else None
if pending:
    with st.container(border=True):
        st.subheader("⚠️ Approval needed")
        for c in pending["tool_calls"]:
            st.write(f"**{c['name']}**")
            st.json(c["args"])
        col1, col2 = st.columns(2)
        if col1.button("Approve", type="primary"):
            graph.invoke(Command(resume="APPROVED"), config)
            st.rerun()
        if col2.button("Reject"):
            graph.invoke(Command(resume="REJECTED"), config)
            st.rerun()
elif prompt := st.chat_input("e.g. Checkout looks slow. Check it and scale it to 6 replicas."):
    with st.spinner("Thinking..."):
        try:
            graph.invoke(new_turn(prompt), config)
        except Exception as e:
            st.error(f"The agent failed: {type(e).__name__}. Check your API key and network.")
    st.rerun()
