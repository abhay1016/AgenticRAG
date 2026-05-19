import os
import re
import atexit

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_store import QDRANT_COLLECTION
from qdrant_store import get_qdrant_client
from qdrant_store import list_sources
from qdrant_store import scroll_source_chunks
from qdrant_store import search_chunks
from sentence_transformers import SentenceTransformer

# Import memory functions from server.py
import sys
import importlib.util
import pathlib
server_path = pathlib.Path(__file__).parent / "server.py"
spec = importlib.util.spec_from_file_location("server", str(server_path))
server = importlib.util.module_from_spec(spec)
sys.modules["server"] = server
spec.loader.exec_module(server)


load_dotenv()

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

llm_client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)

# Lazy initialization of Qdrant client to avoid lock issues
_qdrant_client_instance = None

class QdrantClientProxy:
    """Proxy object that lazy-initializes the Qdrant client on first access."""
    def __getattr__(self, name):
        global _qdrant_client_instance
        if _qdrant_client_instance is None:
            _qdrant_client_instance = get_qdrant_client()
        return getattr(_qdrant_client_instance, name)

qdrant_client = QdrantClientProxy()

def close_qdrant_client():
    global _qdrant_client_instance
    if _qdrant_client_instance is not None:
        _qdrant_client_instance.close()
        _qdrant_client_instance = None

atexit.register(close_qdrant_client)


def ensure_collection():

    if not qdrant_client.collection_exists(QDRANT_COLLECTION):

        raise RuntimeError(
            f"Qdrant collection '{QDRANT_COLLECTION}' not found. "
            "Run build_index.py first."
        )


def list_files_tool():

    files = os.listdir("data")

    return {
        "files": files
    }


def rag_query_tool(query):

    ensure_collection()

    query_lower = re.sub(
        r"[^a-zA-Z0-9._ ]",
        "",
        query.lower()
    )

    retrieved_chunks = []

    for source in list_sources(qdrant_client):

        source_lower = source.lower()

        if source_lower in query_lower:

            for point in scroll_source_chunks(
                qdrant_client,
                source
            ):

                retrieved_chunks.append(
                    f"""
SOURCE: {point.payload['source']}

CONTENT:
{point.payload['chunk']}
"""
                )

    if not retrieved_chunks:

        query_embedding = model.encode([query])

        query_embedding = np.array(
            query_embedding,
            dtype="float32"
        )

        points = search_chunks(
            qdrant_client,
            query_embedding[0],
            limit=3
        )

        for point in points:

            retrieved_chunks.append(
                f"""
SOURCE: {point.payload['source']}

CONTENT:
{point.payload['chunk']}
"""
            )

    context = "\n\n".join(retrieved_chunks)

    return {
        "context": context,
        "retrieved_chunks": retrieved_chunks
    }


def planner_agent(query):

    query_lower = query.lower()

    if "file" in query_lower:

        return {
            "agent": "Planner",
            "route": "list_files",
            "plan": "List the available files, then summarize the result."
        }

    return {
        "agent": "Planner",
        "route": "rag_query",
        "plan": "Retrieve relevant document chunks, then summarize them."
    }


def retriever_agent(query, plan):

    if plan["route"] == "list_files":

        tool_result = list_files_tool()

    else:

        tool_result = rag_query_tool(query)

    return {
        "agent": "Retriever",
        "tool_used": plan["route"],
        "tool_result": tool_result
    }


def build_final_prompt(query, plan, retrieval):

    if retrieval["tool_used"] == "list_files":

        return f"""
You are the Summarizer agent.

Planner Decision:
{plan}

User Question:
{query}

Retrieved File List:
{retrieval['tool_result']}

Generate a helpful direct response.
"""

    # Retrieve relevant memories
    relevant_memories = server.get_relevant_memories(query, top_k=2)

    if retrieval["tool_used"] == "list_files":
        return f"""
You are the Summarizer agent in a multi-agent RAG system.

Answer ONLY using the retrieved context.

If the user asks about a file,
describe the content retrieved from that file directly.

Planner Decision:
{plan}

Retrieved Context:
{retrieval['tool_result']['context']}

User Question:
{query}

Give a direct answer.
"""

    return f"""
You are the Summarizer agent in a multi-agent RAG system.

Relevant Conversation Memory:
{relevant_memories}

Answer ONLY using the retrieved context.

If the user asks about a file,
describe the content retrieved from that file directly.

Planner Decision:
{plan}

Retrieved Context:
{retrieval['tool_result']['context']}

User Question:
{query}

Give a direct answer.
"""


def summarizer_agent(query, plan, retrieval):

    final_prompt = build_final_prompt(
        query,
        plan,
        retrieval
    )

    response = llm_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": final_prompt
            }
        ],
        stream=True
    )

    answer = ""

    for chunk in response:

        delta = chunk.choices[0].delta.content

        if delta:

            answer += delta

    # Store the chat in memory after answering
    server.add_to_conversation_memory(query, answer)

    return {
        "agent": "Summarizer",
        "answer": answer
    }


def run_multi_agent_chat(query):

    planner_result = planner_agent(query)

    retriever_result = retriever_agent(
        query,
        planner_result
    )

    summarizer_result = summarizer_agent(
        query,
        planner_result,
        retriever_result
    )

    return {
        "answer": summarizer_result["answer"],
        "planner": planner_result,
        "retriever": retriever_result,
        "summarizer": {
            "agent": summarizer_result["agent"],
            "answer_length": len(summarizer_result["answer"])
        },
        "agent_flow": [
            planner_result["agent"],
            retriever_result["agent"],
            summarizer_result["agent"]
        ]
    }
