from fastapi import Depends
from fastapi import FastAPI
from fastapi import Header
from fastapi import HTTPException
from pydantic import BaseModel

from ai_service import qdrant_client
from ai_service import run_multi_agent_chat
from ai_service import summarizer_agent, planner_agent, retriever_agent
from fastapi.responses import StreamingResponse
from auth import authenticate_user
from auth import create_token
from auth import create_user
from auth import verify_token
from qdrant_store import QDRANT_COLLECTION
from qdrant_store import list_sources
from tasks import celery_app
from tasks import index_directory_task


app = FastAPI(
    title="RAG AI Assistant API",
    version="1.0.0"
)


class AuthRequest(BaseModel):

    username: str
    password: str


class ChatRequest(BaseModel):

    query: str


class IndexRequest(BaseModel):

    path: str


def get_current_user(authorization: str = Header(default="")):
    # No authentication required, always return a dummy user
    return {"username": "guest"}

    return user


@app.get("/health")
def health():

    collection_exists = qdrant_client.collection_exists(
        QDRANT_COLLECTION
    )

    return {
        "status": "ok",
        "qdrant_collection": QDRANT_COLLECTION,
        "qdrant_ready": collection_exists
    }


@app.post("/auth/signup")
def signup(payload: AuthRequest):

    result = create_user(
        payload.username,
        payload.password
    )

    if not result["ok"]:

        raise HTTPException(
            status_code=400,
            detail=result["message"]
        )

    return result


@app.post("/auth/login")
def login(payload: AuthRequest):

    user = authenticate_user(
        payload.username,
        payload.password
    )

    if not user:

        raise HTTPException(
            status_code=401,
            detail="Invalid username or password."
        )

    return {
        "access_token": create_token(user["username"]),
        "token_type": "bearer",
        "username": user["username"]
    }


@app.get("/me")
def me(user=Depends(get_current_user)):

    return user



# Streaming chat endpoint

@app.post("/chat/stream")
def chat_stream(payload: ChatRequest):
    # Run planner and retriever first (non-streaming)
    planner_result = planner_agent(payload.query)
    retriever_result = retriever_agent(payload.query, planner_result)

    def token_stream():
        # Stream the LLM response chunk by chunk
        for chunk in summarizer_agent_stream(payload.query, planner_result, retriever_result):
            yield chunk

    return StreamingResponse(token_stream(), media_type="text/plain")

# Helper: streaming version of summarizer_agent
def summarizer_agent_stream(query, plan, retrieval):
    from ai_service import llm_client, server, build_final_prompt
    final_prompt = build_final_prompt(query, plan, retrieval)
    response = llm_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": final_prompt}],
        stream=True
    )
    answer = ""
    for chunk in response:
        delta = chunk.choices[0].delta.content
        if delta:
            answer += delta
            yield delta
    # Store the chat in memory after answering
    server.add_to_conversation_memory(query, answer)


@app.get("/documents")
def documents(user=Depends(get_current_user)):

    sources = list_sources(qdrant_client)

    return {
        "collection": QDRANT_COLLECTION,
        "sources": sources
    }


@app.post("/index/background")
def start_background_index(
    payload: IndexRequest,
    user=Depends(get_current_user)
):

    task = index_directory_task.delay(
        payload.path,
        "metadata.json"
    )

    return {
        "status": "Background indexing started",
        "task_id": task.id,
        "path": payload.path,
        "username": user["username"]
    }


@app.get("/tasks/{task_id}")
def task_status(
    task_id: str,
    user=Depends(get_current_user)
):

    task = celery_app.AsyncResult(task_id)

    return {
        "task_id": task_id,
        "state": task.state,
        "result": task.result,
        "username": user["username"]
    }
