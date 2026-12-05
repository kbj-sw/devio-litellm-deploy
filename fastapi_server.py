"""FastAPI で LangGraph エージェントを REST API として公開する。

エンドポイント:
- POST /chat: 1ターンの会話
- thread_id でセッションを継続
"""

from fastapi import FastAPI
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel


@tool
def get_weather(city: str) -> str:
    """都市の天気を返します。"""
    return f"{city}: 晴れ、24°C"


llm = ChatLiteLLM(model="openai/gpt-5-mini")
checkpointer = InMemorySaver()
agent = create_agent(model=llm, tools=[get_weather], checkpointer=checkpointer)

app = FastAPI(title="LiteLLM × LangGraph Agent")


class ChatRequest(BaseModel):
    thread_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    config = {"configurable": {"thread_id": req.thread_id}}
    result = await agent.ainvoke({"messages": [{"role": "user", "content": req.message}]}, config=config)
    return ChatResponse(answer=str(result["messages"][-1].content))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# 起動: uvicorn fastapi_server:app --host 0.0.0.0 --port 8000
