from fastmcp import FastMCP
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
from dotenv import load_dotenv
from qdrant_store import QDRANT_COLLECTION
from qdrant_store import get_qdrant_client
from qdrant_store import list_sources
from qdrant_store import recreate_collection
from qdrant_store import scroll_source_chunks
from qdrant_store import search_chunks
from qdrant_store import upsert_chunks
load_dotenv()
import json
import faiss
from rank_bm25 import BM25Okapi
import numpy as np

stored_data = []
conversation_history = []
last_query = ""
METADATA_PATH = "C:/Users/abhay/Documents/metadata.json"
MEMORY_JSON_PATH = "memory.json"
MEMORY_INDEX_PATH = "memory.index"

# Lazy initialization of Qdrant client
_qdrant_client_instance = None

class QdrantClientProxy:
    """Proxy object that lazy-initializes the Qdrant client on first access."""
    def __getattr__(self, name):
        global _qdrant_client_instance
        if _qdrant_client_instance is None:
            _qdrant_client_instance = get_qdrant_client()
        return getattr(_qdrant_client_instance, name)

qdrant_client = QdrantClientProxy()

 
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)                       


# ========== Conversation Memory (FAISS + JSON) ==========
def load_memory():
    try:
        with open(MEMORY_JSON_PATH, "r", encoding="utf-8") as f:
            memory = json.load(f)
    except Exception:
        memory = []
    return memory

def save_memory(memory):
    with open(MEMORY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(memory, f, ensure_ascii=False, indent=2)

def build_memory_index(memory):
    if not memory:
        return None, None
    texts = [f"Q: {m['question']}\nA: {m['answer']}" for m in memory]
    embeddings = model.encode(texts)
    embeddings = np.array(embeddings, dtype="float32")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    faiss.write_index(index, MEMORY_INDEX_PATH)
    return index, texts

def load_memory_index():
    try:
        index = faiss.read_index(MEMORY_INDEX_PATH)
        return index
    except Exception:
        return None

def add_to_conversation_memory(question, answer):
    memory = load_memory()
    memory.append({"question": question, "answer": answer})
    save_memory(memory)
    build_memory_index(memory)

def search_conversation_memory(query, top_k=3):
    memory = load_memory()
    if not memory:
        return []
    index = load_memory_index()
    if index is None:
        index, texts = build_memory_index(memory)
    else:
        texts = [f"Q: {m['question']}\nA: {m['answer']}" for m in memory]
    query_emb = model.encode([query]).astype("float32")
    D, I = index.search(query_emb, top_k)
    return [texts[i] for i in I[0] if i < len(texts)]

# ========== BM25 Hybrid Search =============
bm25 = None
bm25_chunks = []
bm25_sources = []

def build_bm25_index():
    global bm25, bm25_chunks, bm25_sources
    bm25_chunks = []
    bm25_sources = []
    # Load all chunks from Qdrant (or stored_data)
    try:
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            bm25_chunks.append(item["chunk"])
            bm25_sources.append(item["source"])
        tokenized = [chunk.lower().split() for chunk in bm25_chunks]
        bm25 = BM25Okapi(tokenized)
    except Exception as e:
        bm25 = None

def bm25_search(query, top_k=3):
    global bm25, bm25_chunks, bm25_sources
    if bm25 is None:
        build_bm25_index()
    if bm25 is None or not bm25_chunks:
        return []
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_indices:
        results.append({
            "chunk": bm25_chunks[idx],
            "source": bm25_sources[idx],
            "score": float(scores[idx]),
            "type": "bm25"
        })
    return results

mcp = FastMCP("File Assistant")


def extract_pdf_text(path):

    from pypdf import PdfReader

    content = ""

    reader = PdfReader(path)

    for page in reader.pages:

        text = page.extract_text()

        if text:

            content += text + "\n"

    if content.strip():

        return content

    try:

        import pytesseract
        from pdf2image import convert_from_path

        images = convert_from_path(path)

        for image in images:

            content += pytesseract.image_to_string(image) + "\n"

        return content

    except Exception as e:

        raise RuntimeError(
            "OCR failed. Install Tesseract OCR software and Poppler, "
            "then make sure both are available in PATH. "
            f"Original error: {e}"
        )


@mcp.tool()
def list_files(path: str):
    """
List files from a LOCAL directory on the user's
Windows computer through the MCP server.
"""

    import os

    try:

        print(f"Received path: {path}")

        if not os.path.exists(path):
            return f"Path does not exist: {path}"

        files = os.listdir(path)

        return {
            "path": path,
            "files": files,
            "count": len(files)
        }

    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
def read_file(path: str):
    """
Read a LOCAL text file from the user's Windows computer
through the MCP server.
"""

    try:
        with open(path, "r", encoding="utf-8") as file:
            return file.read()

    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
def search_text(path: str, keyword: str):
    """
    Search for a keyword inside a file.
    """

    try:
        with open(path, "r", encoding="utf-8") as file:
            content = file.read()

        if keyword.lower() in content.lower():
            return f"Keyword '{keyword}' found."

        return f"Keyword '{keyword}' not found."

    except Exception as e:
        return f"Error: {str(e)}"

@mcp.tool()
def read_pdf(path: str):
    """
    Read text content from a PDF file, with OCR fallback for scanned PDFs.
    """

    try:
        return extract_pdf_text(path)

    except Exception as e:
        return f"Error: {str(e)}"
    
@mcp.tool()
def summarize_text(path: str):
    """
    Read a text file and return a short summary.
    """
    try:
        with open(path, "r", encoding="utf-8") as file:
            content = file.read()
        words = content.split()
        short_summary = " ".join(words[:50])
        return f"Summary:\n{short_summary}..."
    except Exception as e:
        return f"Error: {str(e)}"    

# ========== Conversation Memory Integration (Step 1) ==========
def get_relevant_memories(query, top_k=2):
    memories = search_conversation_memory(query, top_k=top_k)
    if not memories:
        return ""
    return "\n\n".join([f"Relevant Memory:\n{m}" for m in memories])

@mcp.tool()
def create_embedding(text: str):
    """
    Create embedding vector from text.
    """
    try:
        from sentence_transformers import SentenceTransformer
        embedding = model.encode(text)
        return embedding.tolist()
    except Exception as e:
        return f"Error: {str(e)}"   

@mcp.tool()
def semantic_search(text: str, query: str):
    """
    Perform semantic similarity search between text and query.
    """
    try:
        import numpy as np
        text_embedding = model.encode(text)
        query_embedding = model.encode(query)
        similarity = np.dot(
            text_embedding,
            query_embedding
        ) / (
            np.linalg.norm(text_embedding)
            * np.linalg.norm(query_embedding)
        )
        return f"Semantic similarity score: {similarity}"
    except Exception as e:
        return f"Error: {str(e)}"

@mcp.tool()
def chunk_text(path: str, chunk_size: int = 100):
    """
    Split text file into smaller chunks.
    """
    try:
        with open(path, "r", encoding="utf-8") as file:
            content = file.read()
        words = content.split()
        chunks = []
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)
        return chunks
    except Exception as e:
        return f"Error: {str(e)}"  

@mcp.tool()
def retrieve_best_chunk(path: str, query: str):
    """
    Retrieve the most semantically relevant chunk from a LOCAL text document on the user's Windows computer using embeddings.
    """
    try:
        import numpy as np
        with open(path, "r", encoding="utf-8") as file:
            content = file.read()
        words = content.split()
        chunk_size = 500
        chunks = []
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)
        query_embedding = model.encode(query)
        best_chunk = ""
        best_score = -1
        for chunk in chunks:
            chunk_embedding = model.encode(chunk)
            similarity = np.dot(
                chunk_embedding,
                query_embedding
            ) / (
                np.linalg.norm(chunk_embedding)
                * np.linalg.norm(query_embedding)
            )
            if similarity > best_score:
                best_score = similarity
                best_chunk = chunk
        return {
            "best_score": float(best_score),
            "best_chunk": best_chunk
        }
    except Exception as e:
        return f"Error: {str(e)}" 

def rag_query_tool(query):

    import re
    import numpy as np

    if not qdrant_client.collection_exists(QDRANT_COLLECTION):

        return {
            "context": "",
            "retrieved_chunks": [],
            "error": f"Qdrant collection '{QDRANT_COLLECTION}' not found."
        }

    query_lower = re.sub(
        r"[^a-zA-Z0-9._ ]",
        "",
        query.lower()
    )

    retrieved_chunks = []

    pairs = []

    # ============================================
    # DIRECT FILE SEARCH
    # ============================================

    for source in list_sources(qdrant_client):

        source_lower = source.lower()

        if source_lower in query_lower:

            for point in scroll_source_chunks(qdrant_client, source):

                chunk_text = f"""
SOURCE: {point.payload['source']}

CONTENT:
{point.payload['chunk']}
"""

                retrieved_chunks.append(chunk_text)

    # ============================================
    # NORMAL SEMANTIC SEARCH
    # ============================================

    if not retrieved_chunks:

        query_embedding = model.encode([query])

        query_embedding = np.array(
            query_embedding,
            dtype="float32"
        )

        points = search_chunks(
            qdrant_client,
            query_embedding[0],
            limit=10
        )

        for point in points:

            chunk_text = f"""
SOURCE: {point.payload['source']}

CONTENT:
{point.payload['chunk']}
"""

            retrieved_chunks.append(chunk_text)

            pairs.append([query, chunk_text])

        # ========================================
        # RERANKING
        # ========================================

        if pairs:

            scores = reranker.predict(pairs)

            scored_chunks = list(
                zip(retrieved_chunks, scores)
            )

            scored_chunks = sorted(
                scored_chunks,
                key=lambda x: x[1],
                reverse=True
            )

            retrieved_chunks = []

            for chunk, score in scored_chunks[:3]:

                retrieved_chunks.append(chunk)

    # ============================================
    # FINAL CONTEXT
    # ============================================

    context = "\n\n".join(retrieved_chunks)

    return {
        "context": context,
        "retrieved_chunks": retrieved_chunks
    }

@mcp.tool()
def build_vector_index(path: str):

    global stored_data

    try:
        import numpy as np
        import json
        import os

        with open(path, "r", encoding="utf-8") as file:
            content = file.read()

        words = content.split()

        chunk_size = 500

        chunks = []
        sources = []

        for i in range(0, len(words), chunk_size):

            chunk = " ".join(words[i:i + chunk_size])

            chunks.append(chunk)
            sources.append(os.path.basename(path))

        embeddings = model.encode(chunks)

        embeddings = np.array(
            embeddings,
            dtype="float32"
        )

        dimension = embeddings.shape[1]

        stored_data = []

        filename = os.path.basename(path)

        for chunk in chunks:

            stored_data.append({
                "chunk": chunk,
                "source": filename
            })

        recreate_collection(
            qdrant_client,
            dimension
        )

        upsert_chunks(
            qdrant_client,
            chunks,
            sources,
            embeddings
        )

        # SAVE METADATA

        with open(
            METADATA_PATH,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                stored_data,
                file,
                ensure_ascii=False,
                indent=2
            )

        return {
            "chunks_indexed": len(chunks),
            "embedding_dimension": dimension,
            "collection": QDRANT_COLLECTION,
            "status": "Qdrant collection created and saved successfully"
        }

    except Exception as e:
        return f"Error: {str(e)}" 

@mcp.tool()
def search_vector_index(query: str):
    """
    Search the Qdrant vector collection using semantic similarity.
    """

    try:
        import numpy as np

        if not qdrant_client.collection_exists(QDRANT_COLLECTION):
            return "Qdrant collection not built yet."

        query_embedding = model.encode([query])

        query_embedding = np.array(
            query_embedding,
            dtype="float32"
        )

        points = search_chunks(
            qdrant_client,
            query_embedding[0],
            limit=10
        )

        results = []

        for point in points:

            results.append({
              "chunk": point.payload["chunk"],
              "source": point.payload["source"],
              "score": float(point.score)})

        return {
           "query": query,
           "collection": QDRANT_COLLECTION,
           "results": results}
 
        

    except Exception as e:
        return f"Error: {str(e)}"  

@mcp.tool()
def build_qdrant_index(path: str):
    """
    Build a Qdrant collection from a LOCAL text file.
    """

    return build_vector_index(path)


@mcp.tool()
def search_qdrant_index(query: str):
    """
    Search the Qdrant document collection.
    """

    return search_vector_index(query)

@mcp.tool()
def hybrid_search(query: str):
    """
    Perform hybrid search using both
    semantic similarity and keyword matching.
    """

    try:
        import numpy as np

        if not qdrant_client.collection_exists(QDRANT_COLLECTION):
            return "Qdrant collection not built yet."

        # Semantic Search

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

        semantic_results = []

        for point in points:

            semantic_results.append({
                "chunk": point.payload["chunk"],
                "source": point.payload["source"],
                "score": float(point.score),
                "type": "semantic"
            })

        # Keyword Search

        keyword_results = []

        query_words = query.lower().split()

        for source in list_sources(qdrant_client):

            for point in scroll_source_chunks(qdrant_client, source):

                chunk_lower = point.payload["chunk"].lower()

                for word in query_words:

                    if word in chunk_lower:

                        keyword_results.append({
                            "chunk": point.payload["chunk"],
                            "source": point.payload["source"],
                            "type": "keyword"
                        })

                        break

        return {
            "query": query,
            "semantic_results": semantic_results,
            "keyword_results": keyword_results
        }

    except Exception as e:
        return f"Error: {str(e)}"         

@mcp.tool()
def conversational_search(query: str):
    """
    Perform conversational semantic search
    using previous query context.
    """

    try:
        import numpy as np

        global last_query

        if not qdrant_client.collection_exists(QDRANT_COLLECTION):
            return "Qdrant collection not built yet."

        combined_query = f"{last_query} {query}"

        query_embedding = model.encode([combined_query])

        query_embedding = np.array(
            query_embedding,
            dtype="float32"
        )

        points = search_chunks(
            qdrant_client,
            query_embedding[0],
            limit=3
        )

        results = []

        for point in points:

            results.append({
                "chunk": point.payload["chunk"],
                "source": point.payload["source"],
                "score": float(point.score)
            })

        last_query = query

        return {
            "current_query": query,
            "previous_query": last_query,
            "combined_query": combined_query,
            "results": results
        }

    except Exception as e:
        return f"Error: {str(e)}"
@mcp.tool()
def index_directory(path: str):
    """
    Index all text and PDF files from a LOCAL directory
    on the user's Windows computer.
    """

    try:
        import os
        import numpy as np

        global stored_data

        stored_data = []

        all_chunks = []
        all_sources = []

        for filename in os.listdir(path):
            print(f"Processing file: {filename}")

            if filename.endswith(".txt"):

                full_path = os.path.join(path, filename)

                with open(full_path, "r", encoding="utf-8") as file:
                    content = file.read()

            elif filename.endswith(".pdf"):

                full_path = os.path.join(path, filename)

                content = extract_pdf_text(full_path)

            else:

                continue

            words = content.split()

            if not words:

                continue

            chunk_size = 500

            chunks = []

            for i in range(0, len(words), chunk_size):

                chunk = " ".join(words[i:i + chunk_size])

                chunks.append(chunk)

            for chunk in chunks:

                all_chunks.append(chunk)
                all_sources.append(filename)

                stored_data.append({
                    "chunk": chunk,
                    "source": filename
                })
        print("Creating embeddings...")            

        embeddings = model.encode(all_chunks)
        print("Embeddings complete")

        embeddings = np.array(
            embeddings,
            dtype="float32"
        )

        dimension = embeddings.shape[1]

        recreate_collection(
            qdrant_client,
            dimension
        )

        upsert_chunks(
            qdrant_client,
            all_chunks,
            all_sources,
            embeddings
        )

        import json

        with open(METADATA_PATH,"w",encoding="utf-8") as file:
            json.dump(
        stored_data,
        file,
        ensure_ascii=False,
        indent=2
    )

        return {
            "documents_indexed": len(set(
                item["source"] for item in stored_data
            )),
            "chunks_indexed": len(all_chunks),
            "collection": QDRANT_COLLECTION,
            "status": "Directory indexed successfully"
        }

    except Exception as e:
        return f"Error: {str(e)}"  

@mcp.tool()
def start_background_index_directory(path: str):
    """
    Queue directory indexing in a Celery background worker.
    """

    try:
        from tasks import index_directory_task

        task = index_directory_task.delay(
            path,
            METADATA_PATH
        )

        return {
            "status": "Background indexing started",
            "task_id": task.id,
            "path": path
        }

    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
def get_background_task_status(task_id: str):
    """
    Check status for a Celery background indexing task.
    """

    try:
        from tasks import celery_app

        task = celery_app.AsyncResult(task_id)

        return {
            "task_id": task_id,
            "state": task.state,
            "result": task.result
        }

    except Exception as e:
        return f"Error: {str(e)}"
 
@mcp.tool()
def add_to_memory(question: str, answer: str):
    """
    Store conversation history in memory.
    """

    global conversation_history

    conversation_history.append({
        "question": question,
        "answer": answer
    })

    return {
        "status": "Memory stored",
        "total_conversations": len(conversation_history)
    }

@mcp.tool()
def show_memory():
    """
    Show stored conversation memory.
    """

    global conversation_history

    return conversation_history    

@mcp.tool()
def save_index():
    """
    Confirm Qdrant collection and metadata are available.
    """

    try:
        if not qdrant_client.collection_exists(QDRANT_COLLECTION):
            return "No Qdrant collection found."

        return {
            "status": "Qdrant persists vectors in its collection storage",
            "collection": QDRANT_COLLECTION,
            "metadata_path": METADATA_PATH
        }

    except Exception as e:
        return f"Error: {str(e)}"
    
@mcp.tool()
def load_index():
    """
    Load metadata and confirm the Qdrant collection exists.
    """

    try:
        import json
        import os

        global stored_data

        # Check if files exist

        if not os.path.exists(METADATA_PATH):
            return "Saved metadata file not found."

        if not qdrant_client.collection_exists(QDRANT_COLLECTION):
            return "Saved Qdrant collection not found."

        # Load metadata

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            stored_data = json.load(file)

        return {
            "status": "Qdrant collection and metadata loaded successfully",
            "total_chunks": len(stored_data),
            "collection": QDRANT_COLLECTION,
            "metadata_path": METADATA_PATH
        }

    except Exception as e:
        return f"Error: {str(e)}"

@mcp.tool()
def index_pdf(pdf_path: str):
    """
    Index a LOCAL PDF document from the user's computer, with OCR fallback.
    """

    try:
        import numpy as np
        import os

        global stored_data

        stored_data = []

        full_text = extract_pdf_text(pdf_path)

        words = full_text.split()

        chunk_size = 500

        chunks = []

        for i in range(0, len(words), chunk_size):

            chunk = " ".join(words[i:i + chunk_size])

            chunks.append(chunk)

        filename = os.path.basename(pdf_path)

        for chunk in chunks:

            stored_data.append({
                "chunk": chunk,
                "source": filename
            })

        embeddings = model.encode(chunks)

        embeddings = np.array(
            embeddings,
            dtype="float32"
        )

        dimension = embeddings.shape[1]

        recreate_collection(
            qdrant_client,
            dimension
        )

        upsert_chunks(
            qdrant_client,
            chunks,
            [filename] * len(chunks),
            embeddings
        )

        return {
            "pdf_indexed": filename,
            "chunks_created": len(chunks),
            "collection": QDRANT_COLLECTION,
            "status": "PDF indexed successfully"
        }

    except Exception as e:
        return f"Error: {str(e)}"      

if __name__ == "__main__":
    mcp.run(transport="stdio")
