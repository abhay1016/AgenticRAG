import os

import requests
import streamlit as st
from dotenv import load_dotenv


load_dotenv()

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://localhost:8000"
)


def api_headers():

    return {
        "Authorization": f"Bearer {st.session_state.auth_token}"
    }



def api_post(path, payload, auth=True, stream=False):
    headers = api_headers() if auth else {}
    response = requests.post(
        f"{API_BASE_URL}{path}",
        json=payload,
        headers=headers,
        timeout=120,
        stream=stream
    )
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except Exception:
            detail = response.text
        raise RuntimeError(detail)
    if stream:
        return response.iter_content(chunk_size=1, decode_unicode=True)
    return response.json()


def api_get(path, auth=True):

    headers = api_headers() if auth else {}

    response = requests.get(
        f"{API_BASE_URL}{path}",
        headers=headers,
        timeout=30
    )

    if response.status_code >= 400:

        detail = response.json().get("detail", response.text)

        raise RuntimeError(detail)

    return response.json()


st.set_page_config(
    page_title="RAG AI Assistant",
    layout="wide"
)

st.title("RAG AI Assistant")



# Always set a default user and token for chat functionality
if "auth_token" not in st.session_state:
    st.session_state.auth_token = "noauth"

if "current_user" not in st.session_state or not st.session_state.current_user:
    st.session_state.current_user = "guest"

with st.sidebar:

    st.write(f"Signed in as `{st.session_state.current_user}`")

    if st.button("Logout"):

        st.session_state.auth_token = None
        st.session_state.current_user = None
        st.rerun()

    try:

        health = api_get("/health", auth=False)
        st.caption(
            f"API: {health['status']} | "
            f"Qdrant: {health['qdrant_ready']}"
        )

    except Exception:

        st.caption("API unavailable")

messages_key = f"messages_{st.session_state.current_user}"

if messages_key not in st.session_state:

    st.session_state[messages_key] = []

for message in st.session_state[messages_key]:

    with st.chat_message(message["role"]):

        st.write(message["content"])

query = st.chat_input("Ask something...")

if query:
    st.session_state[messages_key].append({
        "role": "user",
        "content": query
    })
    with st.chat_message("user"):
        st.write(query)

    try:
        # Streaming response from /chat/stream
        response_stream = api_post("/chat/stream", {"query": query}, stream=True)
        answer = ""
        with st.chat_message("assistant"):
            msg_placeholder = st.empty()
            for chunk in response_stream:
                if chunk:
                    answer += chunk
                    msg_placeholder.markdown(answer)
        st.session_state[messages_key].append({
            "role": "assistant",
            "content": answer
        })
    except Exception as e:
        st.error(f"Error: {str(e)}")
