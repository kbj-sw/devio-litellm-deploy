"""Streamlit で LangGraph エージェントのチャットUIを提供する。

起動: streamlit run streamlit_app.py
"""

import streamlit as st
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM
from langgraph.checkpoint.memory import InMemorySaver


@tool
def get_weather(city: str) -> str:
    """都市の天気を返します。"""
    return f"{city}: 晴れ、24°C"


@st.cache_resource
def get_agent():
    llm = ChatLiteLLM(model="openai/gpt-5-mini")
    checkpointer = InMemorySaver()
    return create_agent(model=llm, tools=[get_weather], checkpointer=checkpointer)


agent = get_agent()
st.title("LiteLLM × LangGraph Chat")

if "thread_id" not in st.session_state:
    import uuid

    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

# 既存メッセージを表示
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 入力
if user_input := st.chat_input("メッセージを入力..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        # ストリーミングで応答
        for event in agent.stream(
            {"messages": [{"role": "user", "content": user_input}]},
            config=config,
            stream_mode="updates",
        ):
            for _node_name, node_state in event.items():
                if "messages" in node_state:
                    last = node_state["messages"][-1]
                    if hasattr(last, "content") and isinstance(last.content, str):
                        full_response = last.content
                        placeholder.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
